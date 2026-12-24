from copy import deepcopy
from typing import Literal, Tuple, Union, List
import torch
from dynamic_network_architectures.architectures.abstract_arch import AbstractDynamicNetworkArchitectures
from torch._dynamo import OptimizedModule

from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.training.lr_scheduler.warmup import Lin_incr_LRScheduler, PolyLRScheduler_offset
from nnunetv2.utilities.get_network_via_name import get_network_from_name
from torch import nn, autocast
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import empty_cache, dummy_context
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from nnunetv2.training.nnUNetTrainer.pretraining.pretrainedTrainer import PretrainedTrainer_Primus
import warnings

# Ugly import guard (mirrors nnunetv2/utilities/get_network_via_name.py): a wrong/old
# dynamic-network-architectures version must not break importing this module. This module is
# imported eagerly by recursive_find_python_class when it traverses training/nnUNetTrainer to
# locate *any* (including standard) trainer, so an unguarded top-level import here would poison
# trainer discovery for unrelated trainings. Primus is only needed when actually building a
# PrimusX network below, where we assert on it.
try:
    from dynamic_network_architectures.architectures.primus import Primus
except ImportError:
    warnings.warn(
        "Unable to import the Primus architecture. Make sure you have a recent "
        "dynamic_network_architectures installed if you intend to finetune Primus checkpoints."
    )
    Primus = None

warmup_stages = Literal["warmup_all", "warmup_decoder", "train_all", "train_decoder"]

class PretrainedTrainer_Primusx(PretrainedTrainer_Primus):

    def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Can be overriden to train same architecture from scratch.
        self.initial_lr = 1e-4
        self.weight_decay = 5e-2
        self.enable_deep_supervision = False
        self.warmup_duration_whole_net = 50  # lin increase whole network
        if not self.use_pretrained_weights:
            self.initial_lr = 3e-4
        self.adaptation_info = self.plans_manager.plans["pretrain_info"]

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
        ) -> nn.Module:
        architecture_class_name = configuration_manager.network_arch_class_name
        arch_init_kwargs = configuration_manager.network_arch_init_kwargs
        # nnUNetv2_preprocess_like_nnssl sets the plan's patch size to the pretraining's recommendation
        input_patch_size = configuration_manager.patch_size
        # this architecture will crash if the patch size is not divisible by 8!
        # Named architectures (e.g. PrimusM/S/L/B, ResEncL) come with arch_init_kwargs == None in the plan;
        # their configuration lives inside get_network_from_name. Only the explicit-kwargs "PrimusX" flavour
        # carries an arch_init_kwargs dict we can build a Primus from directly.
        if not arch_init_kwargs:
            return get_network_from_name(
                architecture_class_name,
                input_channels=num_input_channels,
                output_channels=num_output_channels,
                input_patchsize=input_patch_size,
                allow_init=True,
                deep_supervision=False,
            )
        assert Primus is not None, (
            "The Primus architecture could not be imported from dynamic_network_architectures. "
            "Please install a recent dynamic_network_architectures to finetune Primus checkpoints."
        )
        if 'init_values' in arch_init_kwargs:
            if isinstance(arch_init_kwargs['init_values'], list):
                arch_init_kwargs['init_values'] = arch_init_kwargs['init_values'][0]
        model = Primus(
            num_input_channels,
            arch_init_kwargs['embed_dim'],
            arch_init_kwargs['patch_embed_size'],
            num_output_channels,
            arch_init_kwargs['encoder_eva_depth'],
            arch_init_kwargs['encoder_eva_numheads'],
            input_patch_size,
            drop_path_rate=0.2,
            scale_attn_inner=arch_init_kwargs['scale_attn_inner'],
            init_values=arch_init_kwargs['init_values'],
        )
        return model



class PretrainedTrainer_Primusx_150ep(PretrainedTrainer_Primusx):

    def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Can be overriden to train same architecture from scratch.
        self.warmup_duration_whole_net = 15  # lin increase whole network
        self.num_epochs = 150 # lin increase whole network

class PretrainedTrainer_Primusx_30ep(PretrainedTrainer_Primusx):

    def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Can be overriden to train same architecture from scratch.
        self.warmup_duration_whole_net = 3  # lin increase whole network
        self.num_epochs = 30 # lin increase whole network

class PretrainedTrainer_Primusx_smallerlr(PretrainedTrainer_Primusx):

    def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 3e-5
        self.weight_decay = 5e-2
        self.enable_deep_supervision = False
        self.warmup_duration_whole_net = 50  # lin increase whole network
        if not self.use_pretrained_weights:
            self.initial_lr = 1e-4
        self.adaptation_info = self.plans_manager.plans["pretrain_info"]

class PretrainedTrainer_Primusx_300ep(PretrainedTrainer_Primusx_150ep):

    def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300

class PretrainedTrainer_Primusx_150ep_lr3e4(PretrainedTrainer_Primusx):

    def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Can be overriden to train same architecture from scratch.
        self.warmup_duration_whole_net = 50  # lin increase whole network
        self.num_epochs = 150 # lin increase whole network
        self.initial_lr = 3e-4

class PretrainedTrainer_Primusx_150ep_small_debug(PretrainedTrainer_Primusx):

    def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            device: torch.device = torch.device("cuda"),
    ):
        plans["configurations"][configuration]["patch_size"] = (48, 48, 48)
        plans["configurations"][configuration]["batch_size"] = 2
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Can be overriden to train same architecture from scratch.
        self.warmup_duration_whole_net = 15  # lin increase whole network
        self.num_epochs = 150 # lin increase whole network


class PretrainedTrainer_Primusx_nomirroring(PretrainedTrainer_Primusx):
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

class PretrainedTrainer_Primusx_150ep_nomirroring(PretrainedTrainer_Primusx_150ep):
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes