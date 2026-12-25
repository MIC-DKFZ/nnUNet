import contextlib
import inspect
import multiprocessing
import os
import shutil
import signal
import sys
import warnings
from copy import deepcopy
from datetime import datetime
from time import time, sleep
from typing import Tuple, Union, List
from uuid import uuid4

import numpy as np
import torch
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile, save_json, maybe_mkdir_p
from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform, BGContrast
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.nnunet.random_binary_operator import ApplyRandomBinaryOperatorTransform
from batchgeneratorsv2.transforms.nnunet.remove_connected_components import \
    RemoveRandomConnectedComponentFromOneHotEncodingTransform
from batchgeneratorsv2.transforms.nnunet.seg_to_onehot import MoveSegAsOneHotToDataTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert3DTo2DTransform, Convert2DTo3DTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform
from torch import autocast, nn
from torch import distributed as dist
from torch._dynamo import OptimizedModule
from torch.cuda import device_count
try:
   from torch import GradScaler           # torch >= 2.3
   TORCH_HAS_OLD_GRADSCALER = False
except ImportError:
   from torch.cuda.amp import GradScaler  # torch < 2.3
   TORCH_HAS_OLD_GRADSCALER = True
from torch.nn.parallel import DistributedDataParallel as DDP

from nnunetv2.configuration import ANISO_THRESHOLD, default_num_processes
from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder
from nnunetv2.inference.export_prediction import export_prediction_from_logits, resample_and_save
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.paths import nnUNet_preprocessed, nnUNet_results
from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.logging.nnunet_logger import MetaLogger
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss, DC_and_BCE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import get_tp_fp_fn_from_argmax, get_tp_fp_fn_tn, MemoryEfficientSoftDiceLoss
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.utilities.checkpoints import NO_OPTIMIZER_STATE_WARNING, check_checkpoint_storable, \
    load_checkpoint_file, other_format_filename, remove_checkpoint_files, safetensors_filename, save_checkpoint_file, \
    without_training_state
from nnunetv2.utilities.channels_last import compile_options, convert_to_channels_last, match_optimizer_state_memory_format
from nnunetv2.utilities.collate_outputs import collate_outputs, outputs_to_host
from nnunetv2.utilities.crossval_split import generate_crossval_split
from nnunetv2.utilities.ddp import get_ddp_topology
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.file_path_utilities import check_workers_alive_and_busy
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.helpers import empty_cache, dummy_context, set_default_inductor_cache_dir, \
    compile_available
from nnunetv2.utilities.label_handling.label_handling import convert_labelmap_to_one_hot, determine_num_input_channels
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager


# fused SGD is not in every torch version nnU-Net supports
SGD_HAS_FUSED = 'fused' in inspect.signature(torch.optim.SGD.__init__).parameters

# see nnUNetTrainer._use_channels_last
MAX_BATCH_SIZE_CHANNELS_LAST_EAGER = 16


def zero_missing_momentum_buffers(optimizer: torch.optim.Optimizer) -> None:
    """
    Gives every parameter of a fused SGD param group that has no momentum buffer a zero one. Fused SGD creates the
    buffers with empty_like in its first step, and if GradScaler skips that step (inf / nan gradients) they are never
    written: the next step uses uninitialised memory as momentum. After loading a checkpoint of foreach SGD, parameters
    that had not received a gradient yet have no buffer, and fused SGD fails when some buffers exist and others do not.
    Foreach SGD starts a missing buffer as the gradient, which is what a zero buffer gives: 0.99 * 0 + g = g.
    """
    for group in optimizer.param_groups:
        if group.get('fused') and group.get('momentum', 0) != 0:
            for p in group['params']:
                if optimizer.state[p].get('momentum_buffer') is None:
                    optimizer.state[p]['momentum_buffer'] = torch.zeros_like(p)


class nnUNetTrainer(object):
    # The loss classes _build_loss instantiates. They are class attributes rather than hardcoded names so that a
    # mixin can swap in a different implementation - ChunkedLossMixin does exactly that for the many-class
    # datasets - without having to duplicate _build_loss in every trainer variant. The defaults reproduce the
    # stock behaviour exactly.
    dice_class = MemoryEfficientSoftDiceLoss
    dc_and_ce_class = DC_and_CE_loss

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        # From https://grugbrain.dev/. Worth a read ya big brains ;-)

        # apex predator of grug is complexity
        # complexity bad
        # say again:
        # complexity very bad
        # you say now:
        # complexity very, very bad
        # given choice between complexity or one on one against t-rex, grug take t-rex: at least grug see t-rex
        # complexity is spirit demon that enter codebase through well-meaning but ultimately very clubbable non grug-brain developers and project managers who not fear complexity spirit demon or even know about sometime
        # one day code base understandable and grug can get work done, everything good!
        # next day impossible: complexity demon spirit has entered code and very dangerous situation!

        # OK OK I am guilty. But I tried.
        # https://www.osnews.com/images/comics/wtfm.jpg
        # https://i.pinimg.com/originals/26/b2/50/26b250a738ea4abc7a5af4d42ad93af0.jpg

        self.is_ddp = dist.is_available() and dist.is_initialized()

        # print what device we are using
        if self.is_ddp:  # implicitly it's clear that we use cuda in this case
            assert device.type == 'cuda', f'DDP only works with CUDA devices. You have {device.type}'

            # local_rank is the CUDA device index, global_rank decides who writes files. On a single node the two
            # are identical, across nodes they are not!
            self.local_rank, self.global_rank, self.world_size, self.local_world_size = get_ddp_topology()

            self.device = torch.device(type='cuda', index=self.local_rank)
            torch.cuda.set_device(self.device)

            print(f"The world size is {self.world_size}. I am global rank {self.global_rank}. "
                  f"I am local rank {self.local_rank}. {device_count()} GPUs are available. "
                  f"Setting device to {self.device}")
        else:
            if device.type == 'cuda':
                # we might want to let the user pick this but for now please pick the correct GPU with
                # CUDA_VISIBLE_DEVICES=X
                self.device = torch.device(type='cuda', index=0)
            else:
                self.device = device

            print(f"Using device: {self.device}")

            self.local_rank = 0
            self.global_rank = 0
            self.world_size = 1
            self.local_world_size = 1

        # loading and saving this class for continuing from checkpoint should not happen based on pickling. This
        # would also pickle the network etc. Bad, bad. Instead we just reinstantiate and then load the checkpoint we
        # need. So let's save the init args
        self.my_init_kwargs = {}
        for k in inspect.signature(self.__init__).parameters.keys():
            self.my_init_kwargs[k] = locals()[k]

        ###  Saving all the init args into class variables for later access
        continue_training = plans.pop("continue_training")
        logger_config = {"plans": plans, "configuration": configuration, "fold": fold, "dataset": dataset_json}
        self.plans_manager = PlansManager(plans)
        self.configuration_manager = self.plans_manager.get_configuration(configuration)
        self.configuration_name = configuration
        self.dataset_json = dataset_json
        self.fold = fold

        ### Setting all the folder names. We need to make sure things don't crash in case we are just running
        # inference and some of the folders may not be defined!
        self.preprocessed_dataset_folder_base = join(nnUNet_preprocessed, self.plans_manager.dataset_name) \
            if nnUNet_preprocessed.is_set() else None
        self.output_folder_base = join(nnUNet_results, self.plans_manager.dataset_name,
                                       self.__class__.__name__ + '__' + self.plans_manager.plans_name + "__" + configuration) \
            if nnUNet_results.is_set() else None
        self.output_folder = join(self.output_folder_base, f'fold_{fold}') if self.output_folder_base is not None else None

        self.preprocessed_dataset_folder = join(self.preprocessed_dataset_folder_base,
                                                self.configuration_manager.data_identifier) \
            if self.preprocessed_dataset_folder_base is not None else None
        self.dataset_class = None  # -> initialize
        # unlike the previous nnunet folder_with_segs_from_previous_stage is now part of the plans. For now it has to
        # be a different configuration in the same plans
        # IMPORTANT! the mapping must be bijective, so lowres must point to fullres and vice versa (using
        # "previous_stage" and "next_stage"). Otherwise it won't work!
        self.is_cascaded = self.configuration_manager.previous_stage_name is not None
        self.folder_with_segs_from_previous_stage = \
            join(nnUNet_results, self.plans_manager.dataset_name,
                 self.__class__.__name__ + '__' + self.plans_manager.plans_name + "__" +
                 self.configuration_manager.previous_stage_name, 'predicted_next_stage', self.configuration_name) \
                if self.is_cascaded else None

        ### Some hyperparameters for you to fiddle with
        self.initial_lr = 1e-2
        self.weight_decay = 3e-5
        self.oversample_foreground_percent = 0.33
        self.probabilistic_oversampling = False
        self.num_iterations_per_epoch = 250
        self.num_val_iterations_per_epoch = 50
        self.num_epochs = 1000
        self.current_epoch = 0
        self.enable_deep_supervision = True

        ### Dealing with labels/regions
        self.label_manager = self.plans_manager.get_label_manager(dataset_json)
        # labels can either be a list of int (regular training) or a list of tuples of int (region-based training)
        # needed for predictions. We do sigmoid in case of (overlapping) regions

        self.num_input_channels = None  # -> self.initialize()
        self.network = None  # -> self.build_network_architecture()
        self.optimizer = self.lr_scheduler = None  # -> self.initialize
        self.grad_scaler = (GradScaler("cuda") if not TORCH_HAS_OLD_GRADSCALER else GradScaler()) if self.device.type == 'cuda' else None
        self.loss = None  # -> self.initialize

        ### Simple logging. Don't take that away from me!
        # initialize log file. This is just our log for the print statements etc. Not to be confused with lightning
        # logging
        timestamp = datetime.now()
        maybe_mkdir_p(self.output_folder)
        self.log_file = join(self.output_folder, "training_log_%d_%d_%d_%02.0d_%02.0d_%02.0d.txt" %
                             (timestamp.year, timestamp.month, timestamp.day, timestamp.hour, timestamp.minute,
                              timestamp.second))
        # every rank keeps the local logger (EMA pseudo Dice, checkpoints); external loggers such as W&B only on global
        # rank 0, otherwise each GPU starts its own run and a rank can delete <fold>/wandb while another writes there
        self.logger = MetaLogger(self.output_folder, continue_training, external_loggers=self.global_rank == 0)
        self.logger.update_config(logger_config)

        ### placeholders
        self.dataloader_train = self.dataloader_val = None  # see on_train_start

        ### initializing stuff for remembering things and such
        self._best_ema = None

        ### inference things
        self.inference_allowed_mirroring_axes = None  # this variable is set in
        # self.configure_rotation_dummyDA_mirroring_and_inital_patch_size and will be saved in checkpoints

        ### checkpoint saving stuff
        self.save_every = 50
        self.disable_checkpointing = False

        # progress.png is written at most this often (seconds). 0 plots every epoch
        self.plot_progress_every_s = 60
        self._last_progress_plot = None

        self.was_initialized = False
        self._compile_unavailable_logged = False  # _do_i_compile warns once

        self.print_to_log_file("\n#######################################################################\n"
                               "Please cite the following paper when using nnU-Net:\n"
                               "Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). "
                               "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. "
                               "Nature methods, 18(2), 203-211.\n"
                               "#######################################################################\n",
                               also_print_to_console=True, add_timestamp=False)

        # used to detect if we have received a termination signal because the cluster job is running into timeout ->
        # triggers a graceful exit at the next epoch boundary. SIGUSR1 does not exist on Windows.
        self.exit_training_flag = False
        self._install_exit_signal_handler()

    def initialize(self):
        if not self.was_initialized:
            ## DDP batch size and oversampling can differ between workers and needs adaptation
            # we need to change the batch size in DDP because we don't use any of those distributed samplers
            self._set_batch_size_and_oversample()

            self.num_input_channels = determine_num_input_channels(self.plans_manager, self.configuration_manager,
                                                                   self.dataset_json)

            sig = inspect.signature(self.build_network_architecture)
            if 'plans_manager' in sig.parameters:
                self.network = self.build_network_architecture(
                    self.plans_manager,
                    self.configuration_manager,
                    self.num_input_channels,
                    self.label_manager.num_segmentation_heads,
                    self.enable_deep_supervision
                ).to(self.device)
            else:
                warnings.warn(
                    f"Trainer {self.__class__.__name__} uses the old build_network_architecture signature. "
                    "Please update to the new signature: "
                    "build_network_architecture(plans_manager, configuration_manager, "
                    "num_input_channels, num_output_channels, enable_deep_supervision). "
                    "The old signature will be removed in a future version.",
                    DeprecationWarning, stacklevel=2,
                )
                self.network = self.build_network_architecture(
                    self.configuration_manager.network_arch_class_name,
                    self.configuration_manager.network_arch_init_kwargs,
                    self.configuration_manager.network_arch_init_kwargs_req_import,
                    self.num_input_channels,
                    self.label_manager.num_segmentation_heads,
                    self.enable_deep_supervision
                ).to(self.device)

            self._on_network_built()

            # after _on_network_built, which may replace the network, and before the optimizer is created
            if self._use_channels_last():
                convert_to_channels_last(self.network, self.device)

            self.optimizer, self.lr_scheduler = self.configure_optimizers()

            # compile network for free speedup
            if self._do_i_compile():
                self.print_to_log_file('Using torch.compile...')
                set_default_inductor_cache_dir()
                self.network = torch.compile(self.network, options=compile_options(self.network))

            # if ddp, wrap in DDP wrapper
            if self.is_ddp:
                self.network = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.network)
                # static_graph=True would let DDP optimize its gradient buckets from the first iteration and would
                # also make genuinely unused parameters legal, but it hard-errors on any trainer that changes the
                # graph between iterations (freezing/unfreezing layers, conditional branches). We do not need it.
                # With deep supervision, the weight hack in _build_loss keeps every parameter in the graph. Without
                # it, the decoder still has a segmentation layer for every resolution (so that checkpoints load either
                # way) but only uses the last one, so DDP has to look for unused parameters. That costs <0.3 % of
                # iteration time; keeping it off with deep supervision keeps DDP's check for unexpectedly unused
                # parameters.
                self.network = DDP(
                    self.network,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank,
                    find_unused_parameters=not self.enable_deep_supervision)

            self.loss = self._build_loss()

            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

            # torch 2.2.2 crashes upon compiling CE loss
            # if self._do_i_compile():
            #     self.loss = torch.compile(self.loss)
            self.was_initialized = True

            logger_config_hparas = {
                "initial_lr": self.initial_lr,
                "weight_decay": self.weight_decay,
                "oversample_foreground_percent": self.oversample_foreground_percent,
                "probabilistic_oversampling": self.probabilistic_oversampling,
                "num_iterations_per_epoch": self.num_iterations_per_epoch,
                "num_val_iterations_per_epoch": self.num_val_iterations_per_epoch,
                "num_epochs": self.num_epochs,
                "enable_deep_supervision": self.enable_deep_supervision,
                "batch_size": self.configuration_manager.batch_size
                }
            self.logger.update_config({"hparas": logger_config_hparas})
        else:
            raise RuntimeError("You have called self.initialize even though the trainer was already initialized. "
                               "That should not happen.")

    def _on_network_built(self) -> None:
        """Called by initialize() with the new network on its device, before the optimizer is created and the network is
        compiled and wrapped in DDP. Override it to change the network at this point, for example to load pretrained
        weights (PretrainedTrainer) or to freeze layers."""

    def _use_channels_last(self) -> bool:
        """Faster convolutions with the same result, see nnunetv2/utilities/channels_last.py."""
        # without torch.compile the instance norm runs once per sample, which does not pay off for large batches
        return self.device.type == 'cuda' and \
            (self._do_i_compile() or self.batch_size <= MAX_BATCH_SIZE_CHANNELS_LAST_EAGER)

    def _do_i_compile(self):
        # new default: compile is enabled!

        # compile does not work on mps
        if self.device == torch.device('mps'):
            if 'nnUNet_compile' in os.environ.keys() and os.environ['nnUNet_compile'].lower() in ('true', '1', 't'):
                self.print_to_log_file("INFO: torch.compile disabled because of unsupported mps device")
            return False

        # CPU compile crashes for 2D models. Not sure if we even want to support CPU compile!? Better disable
        if self.device == torch.device('cpu'):
            if 'nnUNet_compile' in os.environ.keys() and os.environ['nnUNet_compile'].lower() in ('true', '1', 't'):
                self.print_to_log_file("INFO: torch.compile disabled because device is CPU")
            return False

        # default torch.compile doesn't work on windows because there are apparently no triton wheels for it
        # https://discuss.pytorch.org/t/windows-support-timeline-for-torch-compile/182268/2
        if os.name == 'nt':
            if 'nnUNet_compile' in os.environ.keys() and os.environ['nnUNet_compile'].lower() in ('true', '1', 't'):
                self.print_to_log_file("INFO: torch.compile disabled because Windows is not natively supported. If "
                                       "you know what you are doing, check https://discuss.pytorch.org/t/windows-support-timeline-for-torch-compile/182268/2")
            return False

        if 'nnUNet_compile' in os.environ.keys() and os.environ['nnUNet_compile'].lower() not in ('true', '1', 't'):
            return False
        # without a working Triton, inductor fails on the first forward pass ('Cannot find a working triton
        # installation', #2115). Run without compile and say why, like the streaming predictor (resolve_compile)
        if self.device.type == 'cuda':
            available, why = compile_available(self.device)
            if not available:
                if not self._compile_unavailable_logged:
                    self.print_to_log_file(f"WARNING: torch.compile is not available ({why}), training without it, "
                                           f"which is slower. If your GPU supports Triton (compute capability >= "
                                           f"7.0), reinstalling the most recent pytorch usually fixes the Triton "
                                           f"installation. Set nnUNet_compile=f to train without compile and "
                                           f"silence this warning")
                    self._compile_unavailable_logged = True
                return False
        return True

    def _save_debug_information(self):
        # saving some debug information
        if self.global_rank == 0:
            dct = {}
            for k in self.__dir__():
                if not k.startswith("__"):
                    if not callable(getattr(self, k)) or k in ['loss', ]:
                        dct[k] = str(getattr(self, k))
                    elif k in ['network', ]:
                        dct[k] = str(getattr(self, k).__class__.__name__)
                    else:
                        # print(k)
                        pass
                if k in ['dataloader_train', 'dataloader_val']:
                    dl = getattr(self, k)
                    if hasattr(dl, 'generator'):
                        dct[k + '.generator'] = str(dl.generator)
                        if hasattr(dl.generator, 'transforms'):
                            try:
                                dct[k + '.generator.transforms'] = str(dl.generator.transforms)
                            except Exception as e:
                                dct[k + '.generator.transforms'] = f"Could not stringify generator.transforms: {type(e).__name__}: {e}"
                    if hasattr(dl, 'num_processes'):
                        dct[k + '.num_processes'] = str(dl.num_processes)
                    if hasattr(dl, 'transform'):
                        dct[k + '.transform'] = str(dl.transform)
            import subprocess
            hostname = subprocess.getoutput(['hostname'])
            dct['hostname'] = hostname
            torch_version = torch.__version__
            if self.device.type == 'cuda':
                gpu_name = torch.cuda.get_device_name()
                dct['gpu_name'] = gpu_name
                cudnn_version = torch.backends.cudnn.version()
            else:
                cudnn_version = 'None'
            dct['device'] = str(self.device)
            dct['torch_version'] = torch_version
            dct['cudnn_version'] = cudnn_version
            save_json(dct, join(self.output_folder, "debug.json"))

    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        """
        This is where you build the architecture according to the plans. There is no obligation to use
        get_network_from_plans, this is just a utility we use for the nnU-Net default architectures. You can do what
        you want. Even ignore the plans and just return something static (as long as it can process the requested
        patch size)
        but don't bug us with your bugs arising from fiddling with this :-P
        This is the function that is called in inference as well! This is needed so that all network architecture
        variants can be loaded at inference time (inference will use the same nnUNetTrainer that was used for
        training, so if you change the network architecture during training by deriving a new trainer class then
        inference will know about it).

        If you need to know how many segmentation outputs your custom architecture needs to have, use the following snippet:
        > label_manager = plans_manager.get_label_manager(dataset_json)
        > label_manager.num_segmentation_heads
        (why so complicated? -> We can have either classical training (classes) or regions. If we have regions,
        the number of outputs is != the number of classes. Also there is the ignore label for which no output
        should be generated. label_manager takes care of all that for you.)

        """
        return get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision)

    def _get_deep_supervision_scales(self):
        if self.enable_deep_supervision:
            deep_supervision_scales = list(list(i) for i in 1 / np.cumprod(np.vstack(
                self.configuration_manager.pool_op_kernel_sizes), axis=0))[:-1]
        else:
            deep_supervision_scales = None  # for train and val_transforms
        return deep_supervision_scales

    @property
    def oversample_foreground_percent(self) -> float:
        """
        Share of each batch that is sampled to contain foreground. Set it for the whole batch (default 0.33). Under DDP,
        _set_batch_size_and_oversample works out each rank's share of it, and from then on reading the attribute
        returns that share (this is what the data loader gets). The value that was set is kept, so calling
        _set_batch_size_and_oversample again splits the batch's value again instead of splitting a rank's share of
        it, which would change how much is oversampled. Setting the attribute discards the share.
        """
        if self._oversample_foreground_percent_this_rank is not None:
            return self._oversample_foreground_percent_this_rank
        return self._oversample_foreground_percent

    @oversample_foreground_percent.setter
    def oversample_foreground_percent(self, value: float):
        self._oversample_foreground_percent = value
        self._oversample_foreground_percent_this_rank = None

    def _set_batch_size_and_oversample(self):
        if not self.is_ddp:
            # set batch size to what the plan says, leave oversample untouched
            self.batch_size = self.configuration_manager.batch_size
        else:
            # batch size is distributed over DDP workers and we need to change oversample_percent for each worker
            global_batch_size = self.configuration_manager.batch_size
            assert global_batch_size >= self.world_size, 'Cannot run DDP if the batch size is smaller than the number of ' \
                                                    'GPUs... Duh.'

            batch_size_per_GPU = [global_batch_size // self.world_size] * self.world_size
            batch_size_per_GPU = [batch_size_per_GPU[i] + 1
                                  if (batch_size_per_GPU[i] * self.world_size + i) < global_batch_size
                                  else batch_size_per_GPU[i]
                                  for i in range(len(batch_size_per_GPU))]
            assert sum(batch_size_per_GPU) == global_batch_size

            sample_id_low = 0 if self.global_rank == 0 else np.sum(batch_size_per_GPU[:self.global_rank])
            sample_id_high = np.sum(batch_size_per_GPU[:self.global_rank + 1])

            # This is how oversampling is determined in DataLoader
            # round(self.batch_size * (1 - self.oversample_foreground_percent))
            # We need to use the same scheme here because an oversample of 0.33 with a batch size of 2 will be rounded
            # to an oversample of 0.5 (1 sample random, one oversampled). This may get lost if we just numerically
            # compute oversample
            global_oversample = self._oversample_foreground_percent  # the batch's value, see oversample_foreground_percent
            oversample = [True if not i < round(global_batch_size * (1 - global_oversample)) else False
                          for i in range(global_batch_size)]

            if sample_id_high / global_batch_size < (1 - global_oversample):
                oversample_percent = 0.0
            elif sample_id_low / global_batch_size > (1 - global_oversample):
                oversample_percent = 1.0
            else:
                oversample_percent = sum(oversample[sample_id_low:sample_id_high]) / batch_size_per_GPU[self.global_rank]

            print("global rank", self.global_rank, "oversample", oversample_percent)
            print("global rank", self.global_rank, "batch_size", batch_size_per_GPU[self.global_rank])

            self.batch_size = batch_size_per_GPU[self.global_rank]
            self._oversample_foreground_percent_this_rank = oversample_percent

    def _build_loss(self):
        if self.label_manager.has_regions:
            loss = DC_and_BCE_loss({},
                                   {'batch_dice': self.configuration_manager.batch_dice,
                                    'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                                   use_ignore_label=self.label_manager.ignore_label is not None,
                                   dice_class=self.dice_class)
        else:
            loss = self.dc_and_ce_class({'batch_dice': self.configuration_manager.batch_dice,
                                         'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1,
                                        weight_dice=1, ignore_label=self.label_manager.ignore_label,
                                        dice_class=self.dice_class)

        if self._do_i_compile():
            # Compile the whole compound loss, not just loss.dc: the dice and the CE start from the same logits, so one
            # graph lets inductor share that work and AOTAutograd recompute instead of saving (-35 % peak VRAM and
            # 1.65x faster for the loss at 119 classes / 160^3). The dice term is bit-identical; the CE's log_softmax
            # runs in fp32 instead of the fp16 of eager autocast, which is closer to an fp64 reference. Measurements and
            # the Dice check against the previous wiring: documentation/changes-for-custom-trainers.md.
            set_default_inductor_cache_dir()
            loss = torch.compile(loss)

        if self.enable_deep_supervision:
            loss = DeepSupervisionWrapper(loss, self._get_deep_supervision_weights())

        return loss

    def _get_deep_supervision_weights(self) -> np.ndarray:
        """
        The weight of each deep supervision output in the loss. Use this in trainers that override _build_loss.
        """
        # we give each output a weight which decreases exponentially (division by 2) as the resolution decreases
        # this gives higher resolution outputs more weight in the loss
        deep_supervision_scales = self._get_deep_supervision_scales()
        weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
        if self.is_ddp:
            # very strange and stupid interaction. DDP crashes and complains about unused parameters due to
            # weights[-1] = 0. Interestingly this crash doesn't happen with torch.compile enabled. Strange stuff.
            # Anywho, the simple fix is to set a very low weight to this.
            weights[-1] = 1e-6
        else:
            weights[-1] = 0

        # we don't use the lowest 2 outputs. Normalize weights so that they sum to 1
        return weights / weights.sum()

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        """
        This function is stupid and certainly one of the weakest spots of this implementation. Not entirely sure how we can fix it.
        """
        patch_size = self.configuration_manager.patch_size
        dim = len(patch_size)
        # todo rotation should be defined dynamically based on patch size (more isotropic patch sizes = more rotation)
        if dim == 2:
            do_dummy_2d_data_aug = False
            # todo revisit this parametrization
            if max(patch_size) / min(patch_size) > 1.5:
                rotation_for_DA = (-15. / 360 * 2. * np.pi, 15. / 360 * 2. * np.pi)
            else:
                rotation_for_DA = (-180. / 360 * 2. * np.pi, 180. / 360 * 2. * np.pi)
            mirror_axes = (0, 1)
        elif dim == 3:
            # todo this is not ideal. We could also have patch_size (64, 16, 128) in which case a full 180deg 2d rot would be bad
            # order of the axes is determined by spacing, not image size
            do_dummy_2d_data_aug = (max(patch_size) / patch_size[0]) > ANISO_THRESHOLD
            if do_dummy_2d_data_aug:
                # why do we rotate 180 deg here all the time? We should also restrict it
                rotation_for_DA = (-180. / 360 * 2. * np.pi, 180. / 360 * 2. * np.pi)
            else:
                rotation_for_DA = (-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi)
            mirror_axes = (0, 1, 2)
        else:
            raise RuntimeError()

        # todo this function is stupid. It doesn't even use the correct scale range (we keep things as they were in the
        #  old nnunet for now)
        initial_patch_size = get_patch_size(patch_size[-dim:],
                                            rotation_for_DA,
                                            rotation_for_DA,
                                            rotation_for_DA,
                                            (0.85, 1.25))
        if do_dummy_2d_data_aug:
            initial_patch_size[0] = patch_size[0]

        self.print_to_log_file(f'do_dummy_2d_data_aug: {do_dummy_2d_data_aug}')
        self.inference_allowed_mirroring_axes = mirror_axes

        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def print_to_log_file(self, *args, also_print_to_console=True, add_timestamp=True):
        if self.global_rank == 0:
            timestamp = time()
            dt_object = datetime.fromtimestamp(timestamp)

            if add_timestamp:
                args = (f"{dt_object}:", *args)

            successful = False
            max_attempts = 5
            ctr = 0
            while not successful and ctr < max_attempts:
                try:
                    with open(self.log_file, 'a+') as f:
                        for a in args:
                            f.write(str(a))
                            f.write(" ")
                        f.write("\n")
                    successful = True
                except IOError:
                    print(f"{datetime.fromtimestamp(timestamp)}: failed to log: ", sys.exc_info())
                    sleep(0.5)
                    ctr += 1
            if also_print_to_console:
                print(*args)
        elif also_print_to_console:
            print(*args)

    def print_plans(self):
        if self.global_rank == 0:
            dct = deepcopy(self.plans_manager.plans)
            del dct['configurations']
            self.print_to_log_file(f"\nThis is the configuration used by this "
                                   f"training:\nConfiguration name: {self.configuration_name}\n",
                                   self.configuration_manager, '\n', add_timestamp=False)
            self.print_to_log_file('These are the global plan.json settings:\n', dct, '\n', add_timestamp=False)

    def configure_optimizers(self):
        # Fused SGD does the whole update in one pass over the parameters instead of several, and GradScaler hands it
        # the inf check on the GPU instead of making the host wait for it every step. It computes the same update as
        # foreach SGD (nnunetv2/tests/test_training_loop_host_overhead.py)
        fused = self.device.type == 'cuda' and SGD_HAS_FUSED
        optimizer = torch.optim.SGD(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                                    momentum=0.99, nesterov=True, **({'fused': True} if fused else {}))
        zero_missing_momentum_buffers(optimizer)
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler

    def plot_network_architecture(self):
        if self._do_i_compile():
            self.print_to_log_file("Unable to plot network architecture: nnUNet_compile is enabled!")
            return

        if self.global_rank == 0:
            try:
                # raise NotImplementedError('hiddenlayer no longer works and we do not have a viable alternative :-(')
                # pip install git+https://github.com/saugatkandel/hiddenlayer.git

                # from torchviz import make_dot
                # # not viable.
                # make_dot(tuple(self.network(torch.rand((1, self.num_input_channels,
                #                                         *self.configuration_manager.patch_size),
                #                                        device=self.device)))).render(
                #     join(self.output_folder, "network_architecture.pdf"), format='pdf')
                # self.optimizer.zero_grad()

                # broken.

                import hiddenlayer as hl
                g = hl.build_graph(self.network,
                                   torch.rand((1, self.num_input_channels,
                                               *self.configuration_manager.patch_size),
                                              device=self.device),
                                   transforms=None)
                g.save(join(self.output_folder, "network_architecture.pdf"))
                del g
            except Exception as e:
                self.print_to_log_file("Unable to plot network architecture:")
                self.print_to_log_file(e)

                # self.print_to_log_file("\nprinting the network instead:\n")
                # self.print_to_log_file(self.network)
                # self.print_to_log_file("\n")
            finally:
                empty_cache(self.device)
        if self.is_ddp:
            dist.barrier()

    def do_split(self):
        """
        The default split is a 5 fold CV on all available training cases. nnU-Net will create a split (it is seeded,
        so always the same) and save it as splits_final.json file in the preprocessed data directory.
        Sometimes you may want to create your own split for various reasons. For this you will need to create your own
        splits_final.json file. If this file is present, nnU-Net is going to use it and whatever splits are defined in
        it. You can create as many splits in this file as you want. Note that if you define only 4 splits (fold 0-3)
        and then set fold=4 when training (that would be the fifth split), nnU-Net will print a warning and proceed to
        use a random 80:20 data split.
        In DDP, only global rank 0 reads or creates splits_final.json and sends the splits to the other ranks, so
        this function must be called by all ranks.
        :return:
        """
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        if self.fold == "all":
            # if fold==all then we use all images for training and validation
            case_identifiers = self.dataset_class.get_identifiers(self.preprocessed_dataset_folder)
            tr_keys = case_identifiers
            val_keys = tr_keys
        else:
            splits_file = join(self.preprocessed_dataset_folder_base, "splits_final.json")
            dataset = self.dataset_class(self.preprocessed_dataset_folder,
                                         identifiers=None,
                                         folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
            # In DDP only global rank 0 touches the split file, the other ranks receive the splits from it. They
            # would otherwise race rank 0 for creating the file, and on a shared filesystem a file that was just
            # created on one node is not necessarily visible on the others yet.
            splits = None
            if self.global_rank == 0:
                # if the split file does not exist we need to create it
                if not isfile(splits_file):
                    self.print_to_log_file("Creating new 5-fold cross-validation split...")
                    all_keys_sorted = list(np.sort(list(dataset.identifiers)))
                    splits = generate_crossval_split(all_keys_sorted, seed=12345, n_splits=5)
                    # Independent trainings (e.g. all folds launched at once) can still race each other for this
                    # file. Publish by atomic rename so that nobody ever reads a partially written file. The split
                    # is seeded, so it does not matter whose file wins.
                    tmp_file = f"{splits_file}.tmp.{uuid4().hex}"
                    try:
                        save_json(splits, tmp_file)
                        os.replace(tmp_file, splits_file)
                    finally:
                        if isfile(tmp_file):
                            os.remove(tmp_file)
                else:
                    self.print_to_log_file("Using splits from existing split file:", splits_file)
                    splits = load_json(splits_file)
                    self.print_to_log_file(f"The split file contains {len(splits)} splits.")
            if self.is_ddp:
                splits_container = [splits]
                dist.broadcast_object_list(splits_container, src=0)
                splits = splits_container[0]

            self.print_to_log_file("Desired fold for training: %d" % self.fold)
            if self.fold < len(splits):
                tr_keys = splits[self.fold]['train']
                val_keys = splits[self.fold]['val']
                self.print_to_log_file("This split has %d training and %d validation cases."
                                       % (len(tr_keys), len(val_keys)))
            else:
                self.print_to_log_file("INFO: You requested fold %d for training but splits "
                                       "contain only %d folds. I am now creating a "
                                       "random (but seeded) 80:20 split!" % (self.fold, len(splits)))
                # if we request a fold that is not in the split file, create a random 80:20 split
                rnd = np.random.RandomState(seed=12345 + self.fold)
                keys = np.sort(list(dataset.identifiers))
                idx_tr = rnd.choice(len(keys), int(len(keys) * 0.8), replace=False)
                idx_val = [i for i in range(len(keys)) if i not in idx_tr]
                tr_keys = [keys[i] for i in idx_tr]
                val_keys = [keys[i] for i in idx_val]
                self.print_to_log_file("This random 80:20 split has %d training and %d validation cases."
                                       % (len(tr_keys), len(val_keys)))
            if any([i in val_keys for i in tr_keys]):
                self.print_to_log_file('WARNING: Some validation cases are also in the training set. Please check the '
                                       'splits.json or ignore if this is intentional.')
        return tr_keys, val_keys

    def get_tr_and_val_datasets(self):
        # create dataset split
        tr_keys, val_keys = self.do_split()

        # load the datasets for training and validation. Note that we always draw random samples so we really don't
        # care about distributing training cases across GPUs.
        dataset_tr = self.dataset_class(self.preprocessed_dataset_folder, tr_keys,
                                        folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
        dataset_val = self.dataset_class(self.preprocessed_dataset_folder, val_keys,
                                         folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
        return dataset_tr, dataset_val

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        # we use the patch size to determine whether we need 2D or 3D dataloaders. We also use it to determine whether
        # we need to use dummy 2D augmentation (in case of 3D training) and what our initial patch size should be
        patch_size = self.configuration_manager.patch_size

        # needed for deep supervision: how much do we need to downscale the segmentation targets for the different
        # outputs?
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # training pipeline
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        # validation pipeline
        val_transforms = self.get_validation_transforms(deep_supervision_scales,
                                                        is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=self.label_manager.foreground_regions if
                                                        self.label_manager.has_regions else None,
                                                        ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = nnUNetDataLoader(dataset_tr, self.batch_size,
                                 initial_patch_size,
                                 self.configuration_manager.patch_size,
                                 self.label_manager,
                                 oversample_foreground_percent=self.oversample_foreground_percent,
                                 sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                 probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoader(dataset_val, self.batch_size,
                                  self.configuration_manager.patch_size,
                                  self.configuration_manager.patch_size,
                                  self.label_manager,
                                  oversample_foreground_percent=self.oversample_foreground_percent,
                                  sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
                                  probabilistic_oversampling=self.probabilistic_oversampling)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None,
                                                        num_processes=allowed_num_processes,
                                                        num_cached=max(6, allowed_num_processes // 2), seeds=None,
                                                        pin_memory=self.device.type == 'cuda', wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val,
                                                      transform=None, num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda',
                                                      wait_time=0.002)
        # # let's get this party started
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val

    @staticmethod
    def get_training_transforms(
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA: RandomScalar,
            deep_supervision_scales: Union[List, Tuple, None],
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
            use_mask_for_norm: List[bool] = None,
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ) -> BasicTransform:
        transforms = []
        if do_dummy_2d_data_aug:
            ignore_axes = (0,)
            transforms.append(Convert3DTo2DTransform())
            patch_size_spatial = patch_size[1:]
        else:
            patch_size_spatial = patch_size
            ignore_axes = None
        transforms.append(
            SpatialTransform(
                patch_size_spatial, patch_center_dist_from_border=0, random_crop=False, p_elastic_deform=0,
                p_rotation=0.2,
                rotation=rotation_for_DA, p_scaling=0.2, scaling=(0.7, 1.4), p_synchronize_scaling_across_axes=1,
                bg_style_seg_sampling=False,
                border_mode_seg='constant',
                padding_value_seg=-1,
            )
        )

        if do_dummy_2d_data_aug:
            transforms.append(Convert2DTo3DTransform())

        transforms.append(RandomTransform(
            GaussianNoiseTransform(
                noise_variance=(0, 0.1),
                p_per_channel=1,
                synchronize_channels=True
            ), apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GaussianBlurTransform(
                blur_sigma=(0.5, 1.),
                synchronize_channels=False,
                synchronize_axes=False,
                p_per_channel=0.5, benchmark=True
            ), apply_probability=0.2
        ))
        transforms.append(RandomTransform(
            MultiplicativeBrightnessTransform(
                multiplier_range=BGContrast((0.75, 1.25)),
                synchronize_channels=False,
                p_per_channel=1
            ), apply_probability=0.15
        ))
        transforms.append(RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.75, 1.25)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1
            ), apply_probability=0.15
        ))
        transforms.append(RandomTransform(
            SimulateLowResolutionTransform(
                scale=(0.5, 1),
                synchronize_channels=False,
                synchronize_axes=True,
                ignore_axes=ignore_axes,
                allowed_channels=None,
                p_per_channel=0.5
            ), apply_probability=0.25
        ))
        transforms.append(RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=1,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1
            ), apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=0,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1
            ), apply_probability=0.3
        ))
        if mirror_axes is not None and len(mirror_axes) > 0:
            transforms.append(
                MirrorTransform(
                    allowed_axes=mirror_axes
                )
            )

        if use_mask_for_norm is not None and any(use_mask_for_norm):
            transforms.append(MaskImageTransform(
                apply_to_channels=[i for i in range(len(use_mask_for_norm)) if use_mask_for_norm[i]],
                channel_idx_in_seg=0,
                set_outside_to=0,
            ))

        transforms.append(
            RemoveLabelTansform(-1, 0)
        )
        if is_cascaded:
            assert foreground_labels is not None, 'We need foreground_labels for cascade augmentations'
            transforms.append(
                MoveSegAsOneHotToDataTransform(
                    source_channel_idx=1,
                    all_labels=foreground_labels,
                    remove_channel_from_source=True
                )
            )
            transforms.append(
                RandomTransform(
                    ApplyRandomBinaryOperatorTransform(
                        channel_idx=list(range(-len(foreground_labels), 0)),
                        strel_size=(1, 8),
                        p_per_label=0.5
                    ), apply_probability=0.4
                )
            )
            transforms.append(
                RandomTransform(
                    RemoveRandomConnectedComponentFromOneHotEncodingTransform(
                        channel_idx=list(range(-len(foreground_labels), 0)),
                        fill_with_other_class_p=0,
                        dont_do_if_covers_more_than_x_percent=0.15,
                        p_per_label=0.5
                    ), apply_probability=0.2
                )
            )

        if regions is not None:
            # the ignore label must also be converted
            transforms.append(
                ConvertSegmentationToRegionsTransform(
                    regions=list(regions) + [ignore_label] if ignore_label is not None else regions,
                    channel_in_seg=0
                )
            )

        if deep_supervision_scales is not None:
            transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))

        return ComposeTransforms(transforms)

    @staticmethod
    def get_validation_transforms(
            deep_supervision_scales: Union[List, Tuple, None],
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ) -> BasicTransform:
        transforms = []
        transforms.append(
            RemoveLabelTansform(-1, 0)
        )

        if is_cascaded:
            transforms.append(
                MoveSegAsOneHotToDataTransform(
                    source_channel_idx=1,
                    all_labels=foreground_labels,
                    remove_channel_from_source=True
                )
            )

        if regions is not None:
            # the ignore label must also be converted
            transforms.append(
                ConvertSegmentationToRegionsTransform(
                    regions=list(regions) + [ignore_label] if ignore_label is not None else regions,
                    channel_in_seg=0
                )
            )

        if deep_supervision_scales is not None:
            transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))
        return ComposeTransforms(transforms)

    def set_deep_supervision_enabled(self, enabled: bool):
        """
        This function is specific for the default architecture in nnU-Net. If you change the architecture, there are
        chances you need to change this as well!
        """
        if self.is_ddp:
            mod = self.network.module
        else:
            mod = self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod

        mod.decoder.deep_supervision = enabled

    def on_train_start(self):
        if not self.was_initialized:
            self.initialize()

        maybe_mkdir_p(self.output_folder)

        # make sure deep supervision is on in the network
        self.set_deep_supervision_enabled(self.enable_deep_supervision)

        self.print_plans()
        empty_cache(self.device)

        # maybe unpack
        if self.global_rank == 0:
            self.dataset_class.unpack_dataset(
                self.preprocessed_dataset_folder,
                overwrite_existing=False,
                num_processes=max(1, round(get_allowed_n_proc_DA() // 2)),
                verify=True)

        if self.is_ddp:
            dist.barrier()

        # dataloaders must be instantiated here (instead of __init__) because they need access to the training data
        # which may not be present  when doing inference. Their workers start reading right away, so this has to come
        # after the unpacking, and in DDP after the barrier: only rank 0 unpacks, and a worker that opens a .npy file
        # while it is being written fails with "mmap length is greater than file size"
        self.dataloader_train, self.dataloader_val = self.get_dataloaders()

        # copy plans and dataset.json so that they can be used for restoring everything we need for inference
        save_json(self.plans_manager.plans, join(self.output_folder_base, 'plans.json'), sort_keys=False)
        save_json(self.dataset_json, join(self.output_folder_base, 'dataset.json'), sort_keys=False)

        # we don't really need the fingerprint but its still handy to have it with the others
        shutil.copyfile(join(self.preprocessed_dataset_folder_base, 'dataset_fingerprint.json'),
                        join(self.output_folder_base, 'dataset_fingerprint.json'))

        # produces a pdf in output folder
        self.plot_network_architecture()

        self._save_debug_information()

        # print(f"batch size: {self.batch_size}")
        # print(f"oversample: {self.oversample_foreground_percent}")

    def on_train_end(self):
        # dirty hack because on_epoch_end increments the epoch counter and this is executed afterwards.
        # This will lead to the wrong current epoch to be stored
        self.current_epoch -= 1
        self.save_checkpoint(join(self.output_folder, "checkpoint_final.safetensors"))
        self.current_epoch += 1

        # now we can delete latest
        if self.global_rank == 0:
            remove_checkpoint_files(join(self.output_folder, "checkpoint_latest.safetensors"))

        self._shutdown_dataloaders()

        empty_cache(self.device)
        self.print_to_log_file("Training done.")

    def _shutdown_dataloaders(self):
        """
        Stops the data augmentation workers, at the end of training and before the exit on a termination signal. Exiting
        with the workers still running kills them under the augmenters' results threads, which then print "One or more
        background workers are no longer alive" tracebacks.
        """
        with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f):
            if self.dataloader_train is not None and \
                    isinstance(self.dataloader_train, (NonDetMultiThreadedAugmenter, MultiThreadedAugmenter)):
                self.dataloader_train._finish()
            if self.dataloader_val is not None and \
                    isinstance(self.dataloader_val, (NonDetMultiThreadedAugmenter, MultiThreadedAugmenter)):
                self.dataloader_val._finish()

    def on_train_epoch_start(self):
        self.network.train()
        self.lr_scheduler.step(self.current_epoch)
        self.print_to_log_file('')
        self.print_to_log_file(f'Epoch {self.current_epoch}')
        self.print_to_log_file(
            f"Current learning rate: {np.round(self.optimizer.param_groups[0]['lr'], decimals=5)}")
        # lrs are the same for all workers so we don't need to gather them in case of DDP training
        self.logger.log('lrs', self.optimizer.param_groups[0]['lr'], self.current_epoch)

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        # Autocast can be annoying
        # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
        # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
        # So autocast will only be active if we have a cuda device.
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            # del data
            l = self.loss(output, target)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        # The loss stays on the device: reading it here would make the host wait for the GPU in every iteration.
        # run_training moves all of an epoch's losses at once (outputs_to_host)
        return {'loss': l.detach()}

    def on_train_epoch_end(self, train_outputs: List[dict]):
        outputs = collate_outputs(train_outputs)

        if self.is_ddp:
            losses_tr = [None for _ in range(self.world_size)]
            dist.all_gather_object(losses_tr, outputs['loss'])
            loss_here = np.vstack(losses_tr).mean()
        else:
            loss_here = np.mean(outputs['loss'])

        self.logger.log('train_losses', loss_here, self.current_epoch)

    def on_validation_epoch_start(self):
        self.network.eval()

    def validation_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        # Autocast can be annoying
        # If the device_type is 'cpu' then it's slow as heck and needs to be disabled.
        # If the device_type is 'mps' then it will complain that mps is not implemented, even if enabled=False is set. Whyyyyyyy. (this is why we don't make use of enabled=False)
        # So autocast will only be active if we have a cuda device.
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            del data
            l = self.loss(output, target)

        # we only need the output with the highest output resolution (if DS enabled)
        if self.enable_deep_supervision:
            output = output[0]
            target = target[0]

        # the following is needed for online evaluation. Fake dice (green line)
        axes = [0] + list(range(2, output.ndim))

        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output) > 0.5).long()
        else:
            # no need for softmax
            output_seg = output.argmax(1)[:, None]

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                # CAREFUL that you don't rely on target after this line!
                target[target == self.label_manager.ignore_label] = 0
            else:
                if target.dtype == torch.bool:
                    mask = ~target[:, -1:]
                else:
                    mask = 1 - target[:, -1:]
                # CAREFUL that you don't rely on target after this line!
                target = target[:, :-1]
        else:
            mask = None

        if self.label_manager.has_regions:
            tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)
        else:
            # Softmax training: the prediction is a single label map, so the confusion matrix over
            # (prediction, target) carries everything and no (b, num_classes, *patch_size) one hot has to
            # exist. That one hot is what made this step the VRAM ceiling on many-class datasets - at 118
            # classes / 192^3 / bs2 it is ~3.3 GB on its own, before get_tp_fp_fn_tn allocates on top.
            # Exactly equivalent to the one hot path (nnunetv2/tests/test_online_evaluation.py).
            tp, fp, fn = get_tp_fp_fn_from_argmax(output_seg, target, output.shape[1], mask=mask)
            del output_seg

        # like the training loss (see train_step), these stay on the device and run_training moves them once per epoch
        tp_hard = tp.detach()
        fp_hard = fp.detach()
        fn_hard = fn.detach()
        if not self.label_manager.has_regions:
            # if we train with regions all segmentation heads predict some kind of foreground. In conventional
            # (softmax training) there needs tobe one output for the background. We are not interested in the
            # background Dice
            # [1:] in order to remove background
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {'loss': l.detach(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}

    def on_validation_epoch_end(self, val_outputs: List[dict]):
        outputs_collated = collate_outputs(val_outputs)
        tp = np.sum(outputs_collated['tp_hard'], 0)
        fp = np.sum(outputs_collated['fp_hard'], 0)
        fn = np.sum(outputs_collated['fn_hard'], 0)

        if self.is_ddp:
            tps = [None for _ in range(self.world_size)]
            dist.all_gather_object(tps, tp)
            tp = np.vstack([i[None] for i in tps]).sum(0)

            fps = [None for _ in range(self.world_size)]
            dist.all_gather_object(fps, fp)
            fp = np.vstack([i[None] for i in fps]).sum(0)

            fns = [None for _ in range(self.world_size)]
            dist.all_gather_object(fns, fn)
            fn = np.vstack([i[None] for i in fns]).sum(0)

            losses_val = [None for _ in range(self.world_size)]
            dist.all_gather_object(losses_val, outputs_collated['loss'])
            loss_here = np.vstack(losses_val).mean()
        else:
            loss_here = np.mean(outputs_collated['loss'])

        # A class absent from BOTH prediction and target gives 0/0 = nan, and the nanmean below drops it -
        # which is what we want: it carries no information about this epoch. On a dataset with many classes
        # that is a good fraction of the label set every epoch, so the invalid-value warning would be printed
        # for every validation epoch; silence it rather than perturbing the denominator, which would turn
        # those classes into hard zeros and pull mean_fg_dice down.
        with np.errstate(invalid='ignore', divide='ignore'):
            global_dc_per_class = [i for i in [2 * i / (2 * i + j + k) for i, j, k in zip(tp, fp, fn)]]
        mean_fg_dice = np.nanmean(global_dc_per_class)
        self.logger.log('mean_fg_dice', mean_fg_dice, self.current_epoch)
        self.logger.log('dice_per_class_or_region', global_dc_per_class, self.current_epoch)
        self.logger.log('val_losses', loss_here, self.current_epoch)

    def on_epoch_start(self):
        self._install_exit_signal_handler()
        self.logger.log('epoch_start_timestamps', time(), self.current_epoch)

    def on_epoch_end(self):
        self.logger.log('epoch_end_timestamps', time(), self.current_epoch)

        self.print_to_log_file('train_loss', np.round(self.logger.get_value('train_losses', step=-1), decimals=4))
        self.print_to_log_file('val_loss', np.round(self.logger.get_value('val_losses', step=-1), decimals=4))
        self.print_to_log_file('Pseudo dice', [np.round(i, decimals=4) for i in
                                               self.logger.get_value('dice_per_class_or_region', step=-1)])
        self.print_to_log_file(
            f"Epoch time: {np.round(self.logger.get_value('epoch_end_timestamps', step=-1) - self.logger.get_value('epoch_start_timestamps', step=-1), decimals=2)} s")

        # a termination signal may have arrived during this epoch, for example because the cluster job is about to
        # hit its time limit. This is where we act on it, so that we always exit on a clean epoch boundary.
        exit_now = self._exit_signal_received()

        # handling periodic checkpointing
        save_latest_checkpoint = (self.current_epoch + 1) % self.save_every == 0 and self.current_epoch != (self.num_epochs - 1)
        if save_latest_checkpoint or exit_now:
            self.save_checkpoint(join(self.output_folder, 'checkpoint_latest.safetensors'))

        self._maybe_save_checkpoint_best()

        if self.global_rank == 0:
            self._maybe_plot_progress(force=exit_now or self.current_epoch == self.num_epochs - 1)

        if exit_now:
            self.print_to_log_file("Epoch ended and termination signal received. checkpoint_latest is written, "
                                   "so let's exit gracefully. Now lets raise the keyboard into the sky and interrupt "
                                   "this madness. Expecting either the user or an automated script to continue this "
                                   "training with --c.")
            self._shutdown_dataloaders()
            sys.exit(0)

        self.current_epoch += 1

    def _maybe_save_checkpoint_best(self):
        """
        Writes checkpoint_best if this epoch's EMA pseudo Dice is the best so far. Called by on_epoch_end; a trainer
        that wants only some epochs to compete overrides this.
        """
        # ema_fg_dice is computed by the logger and can be accessed like this
        if self._best_ema is None or self.logger.get_value('ema_fg_dice', step=-1) > self._best_ema:
            self._best_ema = self.logger.get_value('ema_fg_dice', step=-1)
            self.print_to_log_file(f"Yayy! New best EMA pseudo Dice: {np.round(self._best_ema, decimals=4)}")
            self.save_checkpoint(join(self.output_folder, 'checkpoint_best.safetensors'))

    def _maybe_plot_progress(self, force: bool = False):
        """
        Writes progress.png, at most every self.plot_progress_every_s seconds. Plotting takes 0.4 - 1.2 s and grows with
        the number of epochs, which adds up when epochs are short. The first epoch of a run is always plotted, and
        on_epoch_end forces the last epoch and an epoch that ends with a termination signal.
        """
        now = time()
        if force or self._last_progress_plot is None or now - self._last_progress_plot >= self.plot_progress_every_s:
            self.logger.plot_progress_png(self.output_folder)
            self._last_progress_plot = now

    def save_checkpoint(self, filename: str) -> None:
        """
        Checkpoints are written as safetensors files (see nnunetv2/utilities/checkpoints.py). A .pth filename is
        written as .safetensors, and a .pth file of the same name, left over from an older nnU-Net, is deleted
        afterwards because the new file replaces it.

        checkpoint_final does not keep the optimizer and grad scaler state: training does not continue from it, and
        the optimizer state is as large as the network weights.

        Only global rank 0 writes. Under DDP the other ranks check that the checkpoint can be stored (see
        check_checkpoint_storable), so that one that cannot raises on all ranks at the same point. Raised on rank 0
        alone, the other ranks would wait in their next collective for a rank that is gone, and the job would hang.
        """
        if self.disable_checkpointing:
            self.print_to_log_file('No checkpoint written, checkpointing is disabled')
            return
        filename = safetensors_filename(filename)
        if self.is_ddp:
            mod = self.network.module
        else:
            mod = self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod

        checkpoint = {
            'network_weights': mod.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'grad_scaler_state': self.grad_scaler.state_dict() if self.grad_scaler is not None else None,
            'logging': self.logger.get_checkpoint(),
            '_best_ema': self._best_ema,
            'current_epoch': self.current_epoch + 1,
            'init_args': self.my_init_kwargs,
            'trainer_name': self.__class__.__name__,
            'inference_allowed_mirroring_axes': self.inference_allowed_mirroring_axes,
        }
        if os.path.basename(filename) == 'checkpoint_final.safetensors':
            checkpoint = without_training_state(checkpoint)
        if self.global_rank == 0:
            save_checkpoint_file(checkpoint, filename)
            legacy_file = other_format_filename(filename)
            if isfile(legacy_file):
                os.remove(legacy_file)
        else:
            check_checkpoint_storable(checkpoint)

    def load_checkpoint(self, checkpoint: Union[dict, str]) -> None:
        if not self.was_initialized:
            self.initialize()

        if isinstance(checkpoint, str):
            # either format; checkpoints of older nnU-Net versions are .pth files
            checkpoint = load_checkpoint_file(checkpoint, map_location=self.device)
        # if state dict comes from nn.DataParallel but we use non-parallel model here then the state dict keys do not
        # match. Use heuristic to make it match
        new_state_dict = {}
        for k, value in checkpoint['network_weights'].items():
            key = k
            if key not in self.network.state_dict().keys() and key.startswith('module.'):
                key = key[7:]
            new_state_dict[key] = value

        self.my_init_kwargs = checkpoint['init_args']
        self.current_epoch = checkpoint['current_epoch']
        self.logger.load_checkpoint(checkpoint['logging'])
        self._best_ema = checkpoint['_best_ema']
        self.inference_allowed_mirroring_axes = checkpoint[
            'inference_allowed_mirroring_axes'] if 'inference_allowed_mirroring_axes' in checkpoint.keys() else self.inference_allowed_mirroring_axes

        # messing with state dict naming schemes. Facepalm.
        if self.is_ddp:
            if isinstance(self.network.module, OptimizedModule):
                self.network.module._orig_mod.load_state_dict(new_state_dict)
            else:
                self.network.module.load_state_dict(new_state_dict)
        else:
            if isinstance(self.network, OptimizedModule):
                self.network._orig_mod.load_state_dict(new_state_dict)
            else:
                self.network.load_state_dict(new_state_dict)
        if 'optimizer_state' in checkpoint:
            self._load_optimizer_state(checkpoint['optimizer_state'])
        elif self.current_epoch < self.num_epochs:
            # checkpoint_final has no optimizer state. Only matters if training continues from it
            self.print_to_log_file(NO_OPTIMIZER_STATE_WARNING)
        if self.grad_scaler is not None:
            if checkpoint.get('grad_scaler_state') is not None:
                self.grad_scaler.load_state_dict(checkpoint['grad_scaler_state'])

    def _load_optimizer_state(self, optimizer_state: dict) -> None:
        """
        Optimizer.load_state_dict also restores the implementation flags (fused, foreach) saved with the state. A
        checkpoint written by a differently built optimizer would switch ours: a foreach checkpoint (any training from
        before SGD was fused) turns the fused SGD of configure_optimizers into a non-fused one that GradScaler still
        treats as fused, an AssertionError in the first step. Keep the implementation configure_optimizers chose; the
        state itself is the same for all of them.
        """
        impl_flags = [{k: g[k] for k in ('fused', 'foreach') if k in g} for g in self.optimizer.param_groups]
        self.optimizer.load_state_dict(optimizer_state)
        for group, flags in zip(self.optimizer.param_groups, impl_flags):
            group.update(flags)
        # a foreach checkpoint has no momentum buffer for parameters that had not received a gradient yet
        zero_missing_momentum_buffers(self.optimizer)
        match_optimizer_state_memory_format(self.optimizer)

    def perform_actual_validation(self, save_probabilities: bool = False):
        self.set_deep_supervision_enabled(False)
        self.network.eval()

        if self.is_ddp and self.batch_size == 1 and self.enable_deep_supervision and self._do_i_compile():
            self.print_to_log_file("WARNING! batch size is 1 during training and torch.compile is enabled. If you "
                                   "encounter crashes in validation then this is because torch.compile forgets "
                                   "to trigger a recompilation of the model with deep supervision disabled. "
                                   "This causes torch.flip to complain about getting a tuple as input. Just rerun the "
                                   "validation with --val (exactly the same as before) and then it will work. "
                                   "Why? Because --val triggers nnU-Net to ONLY run validation meaning that the first "
                                   "forward pass (where compile is triggered) already has deep supervision disabled. "
                                   "This is exactly what we need in perform_actual_validation")

        predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                    perform_everything_on_device=True, device=self.device, verbose=False,
                                    verbose_preprocessing=False, allow_tqdm=False)
        predictor.manual_initialization(self.network, self.plans_manager, self.configuration_manager, None,
                                        self.dataset_json, self.__class__.__name__,
                                        self.inference_allowed_mirroring_axes)

        with self.network.no_sync() if self.is_ddp else dummy_context():
            with multiprocessing.get_context("spawn").Pool(default_num_processes) as segmentation_export_pool:
                worker_list = [i for i in segmentation_export_pool._pool]
                validation_output_folder = join(self.output_folder, 'validation')
                maybe_mkdir_p(validation_output_folder)

                # we cannot use self.get_tr_and_val_datasets() here because we might be DDP and then we have to distribute
                # the validation keys across the workers.
                _, val_keys = self.do_split()
                if self.is_ddp:
                    val_keys = val_keys[self.global_rank:: self.world_size]

                dataset_val = self.dataset_class(self.preprocessed_dataset_folder, val_keys,
                                                 folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage)
                next_stages = self.configuration_manager.next_stage_names

                if next_stages is not None:
                    _ = [maybe_mkdir_p(join(self.output_folder_base, 'predicted_next_stage', n)) for n in next_stages]

                results = []

                for i, k in enumerate(dataset_val.identifiers):
                    proceed = not check_workers_alive_and_busy(segmentation_export_pool, worker_list, results,
                                                               allowed_num_queued=2)
                    while not proceed:
                        sleep(0.1)
                        proceed = not check_workers_alive_and_busy(segmentation_export_pool, worker_list, results,
                                                                   allowed_num_queued=2)

                    self.print_to_log_file(f"predicting {k}")
                    data, _, seg_prev = dataset_val.load_case(k)
                    properties = dataset_val.get_properties(k)

                    # we do [:] to convert blosc2 to numpy
                    data = data[:]

                    if self.is_cascaded:
                        seg_prev = seg_prev[:]
                        data = np.vstack((data, convert_labelmap_to_one_hot(seg_prev, self.label_manager.foreground_labels,
                                                                            output_dtype=data.dtype)))
                    with warnings.catch_warnings():
                        # ignore 'The given NumPy array is not writable' warning
                        warnings.simplefilter("ignore")
                        data = torch.from_numpy(data)

                    self.print_to_log_file(f'{k}, shape {data.shape}, global rank {self.global_rank}')
                    output_filename_truncated = join(validation_output_folder, k)

                    prediction = predictor.predict_sliding_window_return_logits(data)
                    prediction = prediction.cpu()

                    # this needs to go into background processes
                    results.append(
                        segmentation_export_pool.starmap_async(
                            export_prediction_from_logits, (
                                (prediction, properties, self.configuration_manager, self.plans_manager,
                                 self.dataset_json, output_filename_truncated, save_probabilities),
                            )
                        )
                    )
                    # for debug purposes
                    # export_prediction_from_logits(prediction, properties, self.configuration_manager, self.plans_manager,
                    #      self.dataset_json, output_filename_truncated, save_probabilities)

                    # if needed, export the softmax prediction for the next stage
                    if next_stages is not None:
                        for n in next_stages:
                            next_stage_config_manager = self.plans_manager.get_configuration(n)
                            expected_preprocessed_folder = join(nnUNet_preprocessed, self.plans_manager.dataset_name,
                                                                next_stage_config_manager.data_identifier)
                            # next stage may have a different dataset class, do not use self.dataset_class
                            dataset_class = infer_dataset_class(expected_preprocessed_folder)

                            try:
                                # we do this so that we can use the dataset class and do not have to hard code how
                                # preprocessed training cases are stored. get_shape only reads the array header.
                                tmp = dataset_class(expected_preprocessed_folder, [k])
                                target_shape = tmp.get_shape(k)
                            except FileNotFoundError:
                                self.print_to_log_file(
                                    f"Predicting next stage {n} failed for case {k} because the preprocessed file is missing! "
                                    f"Run the preprocessing for this configuration first!")
                                continue

                            output_folder = join(self.output_folder_base, 'predicted_next_stage', n)
                            output_file_truncated = join(output_folder, k)

                            # resample_and_save(prediction, target_shape, output_file_truncated, self.plans_manager,
                            #          self.configuration_manager,
                            #          properties,
                            #          self.dataset_json,
                            #          default_num_processes,
                            #          dataset_class)
                            results.append(segmentation_export_pool.starmap_async(
                                resample_and_save, (
                                    (prediction, target_shape, output_file_truncated, self.plans_manager,
                                     self.configuration_manager,
                                     properties,
                                     self.dataset_json,
                                     default_num_processes,
                                     dataset_class),
                                )
                            ))

                _ = [r.get() for r in results]

            # every rank only waited for its OWN exports above. rank 0 evaluates the whole folder, so it must not
            # start before all other ranks are done writing into it - compute_metrics_on_folder is called with
            # chill=True and would silently evaluate whatever subset happens to be on disk.
            if self.is_ddp:
                dist.barrier()

            if self.global_rank == 0:
                # running metric computation only on rank 0, but using more processes if this node hosts more than
                # one GPU: those ranks are idle at the barrier below, so their share of the CPUs is free. Note that
                # this is local_world_size, not world_size - processes on the other nodes are of no use to us here.
                # Unfortunately all other ranks will have to wait for this. Should not take too long in practice.
                metrics = compute_metrics_on_folder(join(self.preprocessed_dataset_folder_base, 'gt_segmentations'),
                                                    validation_output_folder,
                                                    join(validation_output_folder, 'summary.json'),
                                                    self.plans_manager.image_reader_writer_class(),
                                                    self.dataset_json["file_ending"],
                                                    self.label_manager.foreground_regions if self.label_manager.has_regions else
                                                    self.label_manager.foreground_labels,
                                                    self.label_manager.ignore_label, chill=True,
                                                    num_processes=default_num_processes * self.local_world_size)
                for label in metrics["mean"]:
                    self.logger.log_summary(f"final_val/class_{label}_dice", metrics["mean"][label]["Dice"])
                self.logger.log_summary("final_val/foreground_dice", metrics['foreground_mean']["Dice"])
                self.print_to_log_file("Validation complete", also_print_to_console=True)
                self.print_to_log_file("Mean Validation Dice: ", (metrics['foreground_mean']["Dice"]),
                                       also_print_to_console=True)

            self.set_deep_supervision_enabled(True)
            compute_gaussian.cache_clear()

        # deliberately NO barrier here. The other ranks are done and have nothing left to synchronize on, so making
        # them sit in a collective for the duration of rank 0's metric computation would only expose us to the NCCL
        # watchdog timeout on datasets with many cases or many labels.

    def run_training(self):
        self.on_train_start()

        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()

            self.on_train_epoch_start()
            train_outputs = []
            for batch_id in range(self.num_iterations_per_epoch):
                train_outputs.append(self.train_step(next(self.dataloader_train)))
            # the steps leave their outputs on the device (see train_step); the epoch-end hooks get them as numpy
            # arrays, all moved at once
            self.on_train_epoch_end(outputs_to_host(train_outputs))

            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val)))
                self.on_validation_epoch_end(outputs_to_host(val_outputs))

            self.on_epoch_end()

        self.on_train_end()

    def _install_exit_signal_handler(self):
        """
        Installs exit_training as the SIGUSR1 handler. on_epoch_start installs it again every epoch because
        torch.compile can take it away: when Triton compiles kernels in this process, its LLVM installs native handlers
        for SIGUSR1 (and SIGTERM, SIGUSR2, ...) that swallow the signal. signal.getsignal() keeps returning our handler
        when that happens, so there is nothing to check, we just set it again. A signal that arrives while kernels
        are being compiled (in practice: during the first epoch) is still lost. SIGUSR1 does not exist on Windows.
        """
        if hasattr(signal, 'SIGUSR1'):
            signal.signal(signal.SIGUSR1, self.exit_training)

    def exit_training(self, *args, **kwargs):
        """
        SIGUSR1 handler. Does nothing but set a flag: a signal handler interrupts the main thread at an arbitrary
        point, so anything that takes a lock (logging, printing, file I/O) can deadlock here. The flag is picked up
        by _exit_signal_received() at the next epoch boundary, which is also where we log it.
        """
        self.exit_training_flag = True

    def _exit_signal_received(self) -> bool:
        """
        Has ANY rank been asked to stop? Whether a scheduler signals every process of a job or only the batch
        script differs between sites, and torchrun does not forward SIGUSR1 to its workers at all (it only handles
        TORCHELASTIC_SIGNALS_TO_HANDLE, by default SIGTERM,SIGINT,SIGHUP,SIGQUIT). So one signalled rank is enough:
        the flag is reduced across the job here and everyone exits together. Without this a single signalled rank
        would exit on its own and leave the others hanging until the NCCL timeout.
        """
        if not self.is_ddp:
            return self.exit_training_flag

        flag = torch.tensor([int(self.exit_training_flag)], dtype=torch.int32, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        exit_now = bool(flag.item())
        if exit_now and not self.exit_training_flag:
            self.print_to_log_file("Another rank received a termination signal.")
        return exit_now
