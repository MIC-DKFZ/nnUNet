# Changes that affect custom trainers

## The U-Nets run in channels-last memory format

With torch >= 2.5, `nnUNetTrainer.initialize` (on GPUs of the Ampere generation or newer) and the predictors (there and
on the CPU) convert the U-Nets of dynamic_network_architectures with `convert_to_channels_last`
(`nnunetv2/utilities/channels_last.py`), because cuDNN and oneDNN otherwise convert the input and output of every
convolution. The network object, its parameters and its state dict stay the same, and its inputs and outputs stay
contiguous. Other networks, also subclasses of these U-Nets, are not touched.

- Code that calls parts of the network directly (`self.network.encoder(x)`) or hooks into its layers gets channels-last
  features. `.view()` across the channel dimension raises an error on them: use `.reshape()`. The instance norms are
  subclasses of `nn.InstanceNorm2d` / `nn.InstanceNorm3d`.
- A trainer that compiles the network itself should pass `options=compile_options(self.network)` to `torch.compile`.
- A trainer that loads the state of its optimizer without `_load_optimizer_state` must call
  `match_optimizer_state_memory_format(self.optimizer)` afterwards. Checkpoints store the state contiguous, and with that
  fused optimizers raise an error or silently combine the values of different weights.
- A trainer opts out by returning `False` from `_use_channels_last`.

## ResEnc planners: own data folder with a custom target spacing or preprocessor

`ResEncUNetPlanner.generate_data_identifier` (also used by `nnUNetPlannerResEncM/L/XL`) returns `nnUNetPlans_2d` and
`nnUNetPlans_3d_fullres` only if the preprocessed data is that of the default planner. With `overwrite_target_spacing`, a
`preprocessor_name` other than `DefaultPreprocessor` or `suppress_transpose` it now returns
`<plans_name>_<configuration>`. Before, preprocessing such a plan replaced the data of `nnUNetPlans`.

- Plans that exist are not changed. After re-planning with one of these options, preprocess again.
- A planner that inherits from these classes and always passes one of these options gets its own folder as well. To keep
  sharing `nnUNetPlans_*`, override `generate_data_identifier`.

## `nnUNetTrainer._get_deep_supervision_weights`: the deep supervision weights for a custom `_build_loss`

`_build_loss` used to compute the weights of the deep supervision outputs inline. They now come from the new method
`_get_deep_supervision_weights`. The values are the same as before. The loss trainers in `variants/loss` use it too. They
used to set the last weight to 0, also under DDP, so without `torch.compile` multi-GPU training stopped in the second
iteration with `Expected to have finished reduction in the prior iteration before starting a new one`.

A custom trainer that copied `weights[-1] = 0` into its `_build_loss` has the same problem. Replace the computation:

```python
if self.enable_deep_supervision:
    loss = DeepSupervisionWrapper(loss, self._get_deep_supervision_weights())
```

## Pretrained trainers use `nnUNetTrainer.initialize`; new hook `_on_network_built`

`PretrainedTrainer`, `PretrainedTrainer_Primusx` and `DynamicPretrainedTrainer` had their own copies of `initialize`.
They now use `nnUNetTrainer.initialize`, so everything that is added there applies to them too. Trainings are the same as
before. The hyperparameters are now also sent to the logger, as for all other trainers.

`initialize` calls the new method `_on_network_built()` right after the network was built and moved to its device, before
the optimizer is created and the network is compiled and wrapped in DDP. It does nothing in `nnUNetTrainer`. Trainers
that load weights or freeze layers can override it instead of copying `initialize`:

```python
class MyTrainer(nnUNetTrainer):
    def _on_network_built(self) -> None:
        super()._on_network_built()
        self.network.load_state_dict(...)
```

Trainers derived from one of the pretrained trainers that call `super().initialize()` or do not touch `initialize` need no
change. A trainer with its own copy of `initialize` keeps working, but its copy does not call `_on_network_built`. To load
the weights in another way, override `_load_pretrained_weights_into_network(**kwargs)`.

## Planning: 2D data gets 2D plans only

When exactly one axis has size 1 in every case (after cropping to the nonzero region), the dataset is planned as 2D
data: `determine_transpose` puts that axis first wherever it is stored, and `plan_experiment` plans no 3d
configurations for it. Before, a size 1 axis read last or in the middle (sagittal or coronal slices, `(H, W, 1)` arrays
written with SimpleITK's `GetImageFromArray`) stayed in place, and 2D images with different pixel spacings could get a
3d_fullres configuration in which some cases are two slices thick. All other datasets get the same plans as before.
With `suppress_transpose` the axis order stays as it is.

- Plans that exist are not changed. Re-planning a 2D dataset in place no longer keeps the 3d_fullres, 3d_lowres and
  3d_cascade_fullres of the existing plans file (`save_plans`, with a warning). Other configurations are kept as
  before; if `transpose_forward` changed, `save_plans` warns that they were planned for the old axis order. Preprocess
  again after re-planning: data preprocessed with the old plans is in the old axis order.
- In a custom planner, `determine_transpose` returns before calling `determine_fullres_target_spacing` for these
  datasets, so neither that method nor `overwrite_target_spacing` decides their transpose anymore. A planner that
  replaces `determine_transpose`, `plan_experiment` or `save_plans` does not get the corresponding part of the
  change.

## The default reader reorients to RAS: `SimpleITKIOWithReorient`

`SimpleITKIOWithReorient` now comes before `SimpleITKIO` in `LIST_OF_IO_CLASSES`, so
`determine_reader_writer_from_file_ending` and `determine_reader_writer_from_dataset_json` return it for .nii.gz, .nrrd,
.mha and the other SimpleITK formats (unless dataset.json names a reader). Code that reads images with the reader they
return gets arrays in RAS orientation, not in stored array order. Both functions take a new argument `io_classes`;
`io_classes=LIST_OF_IO_CLASSES_BEFORE_2_9` gives the old order and with it `SimpleITKIO`.

- The dataset fingerprint has a new key `image_reader_writer`, the reader it was extracted with.
  `ExperimentPlanner.determine_reader_writer` returns that reader. For a fingerprint without the key (extracted
  before 2.9.0) it chooses with `LIST_OF_IO_CLASSES_BEFORE_2_9`. If the reader it would choose now differs from the
  fingerprint's (dataset.json changed), it raises an error that asks to extract the fingerprint again. Planners that
  override `determine_reader_writer` are not affected.
- `SimpleITKIOWithReorient` reads images that are not 3D (2D images, and 4D images that hold several channels) as
  `SimpleITKIO` does, instead of raising an error. Their `properties['sitk_stuff']['original_orientation']` is
  `None`, and `write_seg` writes them without reorientation.
- `ensemble_folders` and `ensemble_crossvalidations` raise an error if the `plans.json` files of the folders name
  different image readers.

## `-num_gpus X`: the launcher passes SIGUSR1 on to its workers

The process that `nnUNetv2_train -num_gpus X` starts spawns one worker per GPU. It used to have no `SIGUSR1` handler,
so the signal terminated it, and its workers died with it before they could write a checkpoint. It now passes the
signal on to the workers (`spawn_forwarding_sigusr1` in `nnunetv2/run/run_training.py`), so signalling the launcher,
or every process of the job, stops the training gracefully like signalling a worker does. The workers start with
`SIGUSR1` ignored until `nnUNetTrainer.__init__` installs its handler. A custom trainer that installs no handler
(overriding `_install_exit_signal_handler`) now ignores `SIGUSR1` in `-num_gpus` runs, where the signal used to kill
the worker. Nothing changes for single-GPU training and `torchrun`.

## DDP: W&B runs on global rank 0 only

With `nnUNet_wandb_enabled=1`, `nnUNetTrainer` now creates the W&B logger on global rank 0 only
(`MetaLogger(..., external_loggers=self.global_rank == 0)`). Before, every rank started its own run. A custom trainer
that uses W&B directly on every rank (`wandb.log(...)`, or the loggers in `self.logger.loggers`) now fails on the
other ranks: guard that code with `if self.global_rank == 0:`. Nothing changes without DDP.

## No pickles: case properties are JSON files, older pickles are loaded restricted

Loading a pickle can run any code the file contains, and nnU-Net's folders (preprocessed data, predictions, trained
models) get shared. nnU-Net therefore writes no pickles anymore and loads the pickles of older versions only
restricted. See [SECURITY.md](../SECURITY.md) for what nnU-Net considers safe to load.

- **Case properties** (spacing, crop box, shapes, reader metadata) go to `<case>_properties.json` instead of
  `<case>.pkl`: in preprocessed data, and next to exported probabilities (`nnUNetv2_predict --save_probabilities`,
  `nnUNetv2_ensemble --save_npz`, the `.b2nd` files of streaming inference). The file is compact JSON in which tuples,
  numpy scalars and arrays and dicts with non-string keys are tagged (the encoding checkpoints use for their non-tensor
  data), so reading it returns the same dict, types included. One file per case as before, and on disk as small: the
  current properties are 0.6-1 KB, so on usual file systems both formats take one 4 KB block. Writing
  `<case>_properties.json` removes a `<case>.pkl` an older version left next to it (for example when predicting into
  an old output folder), which would no longer match. If an older version writes a `<case>.pkl` next to a
  `<case>_properties.json` later, the newer of the two is read.
- **Postprocessing** is only written to `postprocessing.json`, which every nnU-Net v2 version has written next to
  `postprocessing.pkl`. `nnUNetv2_apply_postprocessing` takes it with `-pp_file`; `-pp_pkl_file` still works as the old
  name of the option, and a `postprocessing.pkl` passed to it is replaced by the `postprocessing.json` next to it.
  `postprocessing_file` in `inference_information.json` (`nnUNetv2_find_best_configuration`) now names the
  `postprocessing.json`. Only the functions in `POSTPROCESSING_FUNCTIONS`
  (`nnunetv2/postprocessing/remove_connected_components.py`) are applied. `determine_postprocessing` deletes the
  `postprocessing.pkl` of an older version in the folder it writes to, so the two cannot disagree.
- **Older data keeps working**, without preprocessing or training again: `<case>.pkl`, `postprocessing.pkl` and `.pth`
  checkpoints are loaded with a restricted unpickler that only rebuilds plain data and numpy arrays and scalars (and
  tensors, for `.pth`). A file that asks for anything else is refused with an `UntrustedPickleError` that names what it
  asked for. To load such a file anyway, if you trust it, set the environment variable `nnUNet_allow_unsafe_pickle=1`.
  `.pth` checkpoints are loaded with `torch.load(weights_only=True)` from torch 2.6 on. Before 2.6 torch's restricted
  loading can be tricked into running code (CVE-2025-32434), so there nnU-Net's own restricted unpickler does it, and
  TorchScript archives and the pre-zip formats of torch < 1.6 (which nnU-Net v2 never wrote) are refused. Pretrained
  nnssl weights (`nnUNetv2_preprocess_like_nnssl`, `nnUNetv2_plan_like_dynamic`, `nnUNetv2_train_pretrained`) are
  loaded the same way.
- **Plans files can only name `torch.nn.Module` classes** for the network (`network_class_name`) and for the
  architecture arguments listed in `_kw_requires_import` (`conv_op`, `norm_op`, `nonlin`, ...), and only from torch,
  dynamic_network_architectures, nnunetv2, packages registered as nnU-Net plugins, packages listed in the environment
  variable `nnUNet_trusted_packages` or packages that are already imported, from no module whose name starts with `_`.
  nnU-Net imports these names (which runs the module) and calls them with arguments from the plans, so in a shared
  model anything else could run code (`"nonlin": "os.system"` with `"nonlin_kwargs": {"command": ...}`). Every plans
  file nnU-Net generates names only such classes. Names that cannot be found are passed on as `None`, as before.
- **Exported model zips** (`nnUNetv2_export_model_to_zip`) contain no `.pkl` files.
- nnU-Net versions before this change cannot read preprocessed data or probability exports written by this version
  (they look for `<case>.pkl`), and cannot apply postprocessing determined by it (no `postprocessing.pkl`).

What custom code needs to know:

- **Reading case properties.** Old: `load_pickle(join(folder, case + '.pkl'))`. New: `load_properties(join(folder,
  case))` from `nnunetv2.utilities.serialization`, which reads `<case>_properties.json` and falls back to `<case>.pkl`.
  Within nnU-Net, `nnUNetBaseDataset.get_properties(identifier)` does that.
- **Writing case properties.** Old: `write_pickle(properties, output_filename_truncated + '.pkl')`. New:
  `save_properties(properties, output_filename_truncated)`. Custom dataset classes whose `save_case` still writes a
  `.pkl` keep working (it is read restricted), but should switch.
- **Custom image readers** must return properties that are plain data: `None`, `bool`, `int`, `float`, `str`, lists,
  tuples, dicts and numpy scalars and arrays of bool, int or float. Anything else raises a `ValueError` naming the
  entries when the properties are written (preprocessing, probability export). Old `<case>.pkl` files whose properties
  contain other objects are refused when read; set `nnUNet_allow_unsafe_pickle=1` if you trust them.
- **Postprocessing.** Old: `load_pickle(postprocessing_pkl)`. New: `load_postprocessing(postprocessing_file)` from
  `nnunetv2.postprocessing.remove_connected_components` (json, or a legacy pkl). `determine_postprocessing` returns
  `pp_fns, pp_fn_kwargs` as before. Regions in the kwargs come back from JSON as lists, which select the same voxels as
  the tuples.
- **Custom architectures from plans** whose `_kw_requires_import` entries are not `nn.Module` classes (functions,
  dtypes, ...) now raise a `ValueError`. Build such networks in your trainer (`build_network_architecture`). Classes
  from your own package need it registered as a plugin or listed in `nnUNet_trusted_packages`, see
  [plans-and-configuration.md](reference/plans-and-configuration.md#use-an-architecture-from-your-own-package). Old:
  `pydoc.locate(name)` on a plans entry. New: `locate_module_class(name)` from
  `nnunetv2.utilities.get_network_from_plans`.
- `StreamingProbabilityWriter.pkl_path` is gone (the properties go to `output_file_truncated + '_properties.json'`).
  The second argument of `extract_sampling_locations.extract_case` is the case's path without file ending
  (`case_file_truncated`) instead of its `.pkl` (`pkl_file`).
- Loading legacy `.pth` checkpoints yourself: `load_checkpoint_file` from `nnunetv2.utilities.checkpoints` (reads both
  formats), or `torch_load_restricted(filename, map_location=...)` from `nnunetv2.utilities.serialization`.

## Streaming inference writes probabilities; nnU-Net requires blosc2 >= 4.15

`nnUNetv2_predict_streaming --save_probabilities` and `save_probabilities=True` on the `nnUNetPredictorStreaming`
`predict_*` methods write the predicted probabilities slice by slice to `<case>.b2nd` (a blosc2 array, `uint16`
`p * 65535`; `--float32` / `probability_dtype = 'float32'` for lossless float32 probabilities, with a warning about file
size and speed) plus `<case>_properties.json`; see
[streaming inference](how-to/run-inference-streaming.md#probability-export) and
`nnunetv2/inference/streaming_probabilities.py`. The new keyword arguments come last, so existing calls are unchanged;
`_predict_and_export_streaming` and `_predict_case_2d` take an optional `probability_writer`, and
`nnUNetPredictor.probabilities_file_ending` (`.npz`; `.b2nd` for the streaming predictor) names the file that
`--continue_prediction` looks for. `nnUNetv2_ensemble` does not read `.b2nd` files.

nnU-Net now requires `blosc2>=4.15.0` (was `>=4.1.0`): it writes these files 2-3x faster than 4.14.1. blosc2 needs
Python 3.11 or newer since 4.4.1, so nnU-Net now requires Python >= 3.11 (was 3.10).

## Foreground training patches are always centered on a foreground voxel

`nnUNetDataLoader.get_bbox` centers a foreground patch on a randomly chosen foreground voxel. Up to 2.8.1 it then moved
the patch so that it did not reach past the lower border of the case, but not at the upper border (reported in GitHub PR
#3033). Now the patch is not moved at all. Near the border of a case it reaches into the padding, at both borders alike.
With an ignore label, this also holds for the patches that are centered on an annotated voxel. Random patches are placed
as before: inside the case, and centered on cases that are smaller than the patch. Both the training and the validation
dataloader do this.

We compared this with two alternatives in 5-fold cross-validation on 9 datasets (ResEnc-L, 3d_fullres, one training per
fold). Mean foreground Dice was 0.8266, against 0.8246 with the placement of 2.8.1. That difference is not statistically
significant. Keeping foreground patches inside the case at both borders gave 0.8234. 2d and 3d_lowres use the same code
but were not measured.

The arguments of `nnUNetDataLoader` and `get_bbox` are unchanged. A subclass that overrides `get_bbox` without calling
it keeps its own placement.

## Progressive growing of patch size: `PGPSEfficiencyMixin` and trainers that use it

`nnunetv2/training/nnUNetTrainer/variants/patch_size/nnUNetTrainer_PGPS.py` adds `PGPSEfficiencyMixin`, the progressive
patch size schedule of [Progressive Growing of Patch Size](https://arxiv.org/abs/2510.23241) (PGPS-Efficiency), and the
trainers `nnUNetTrainer_PGPS`, `nnUNetTrainer_PGPS_2700epochs`, `nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_2700epochs_SV`
and `nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_5400epochs_SV` (see [Train models](how-to/train-models.md)). Mix it in first
to give your own trainer PGPS. Nothing changes for existing trainers.

- The stage patch size is written into the trainer's configuration manager; `plans.json` keeps the configured one. The
  dataloaders are built again at every stage switch, and only the last stage writes `checkpoint_best`.
- With `torch.compile` on CUDA, the training steps of stages with up to `pgps_cudagraph_max_patch_voxels` voxels per patch
  run as CUDA graphs (same numerics). `pgps_cudagraphs = False` switches them off.
- While a PGPS trainer runs, all compiled code is dropped at every stage switch (`torch._dynamo.reset()`), and in the stage
  whose bottleneck has a single voxel, InstanceNorm's check for more than one spatial element is skipped inside the steps
  of that stage only. No global setting of torch.compile is changed.

## Streaming final validation: `StreamingValidationMixin` and trainers that use it

`nnunetv2/training/nnUNetTrainer/variants/validation/nnUNetTrainer_streamingValidation.py` adds
`StreamingValidationMixin`, which replaces `perform_actual_validation` with one through `nnUNetPredictorStreaming`.
The stock final validation resamples the full `(num_classes, *original_shape)` probability volume of every case on the
CPU and runs out of RAM with many classes on large images; the streaming one never builds that volume. Training is
unchanged. Resampling follows the plans as in `nnUNetv2_predict_streaming`, so the validation segmentations match those
of the stock validation up to float rounding at argmax boundaries; plans whose resampling streaming cannot reproduce
(e.g. cubic) get torch trilinear and a warning in the training log. 3d configurations only; no cascade, next-stage
prediction or probability export; the trainers check this at `initialize`, so an unsupported configuration fails
before training, not after it.

New trainers: `nnUNetTrainer_SV`, `nnUNetTrainer_2000epochs_NoMirroring_SV`, and
`nnUNetTrainer_DASegOrd0_NoMirroring_SV` with `_2000epochs_SV` / `_5000epochs_SV` versions (order-0 segmentation
resampling in the spatial augmentation, no mirroring, `ChunkedLossMixin`). Mix `StreamingValidationMixin` in first
to give your own trainer streaming validation. Nothing changes for existing trainers.

## NIfTI readers: images already in memory, and fewer copies of the image

`NibabelIO` / `NibabelIOWithReorient` gained `read_nibabel_images` and `seg_to_nibabel`, `SimpleITKIO` /
`SimpleITKIOWithReorient` gained `read_sitk_images` and `seg_to_sitk`. They take images that are already in memory
(nibabel / SimpleITK image objects, for example handed over by another tool) and return exactly what `read_images`
returns for the same images stored as files; `seg_to_*` return the image that `write_seg` would write.
`read_images` and `write_seg` now go through them. A custom reader that overrides `read_images` or `write_seg` works
as before; the new in-memory methods do not go through those overrides. `SimpleITKIOWithReorient` no longer defines
its own `write_seg`: it inherits `SimpleITKIO.write_seg`, which writes `seg_to_sitk`'s (reoriented) image, so the
written files are unchanged.

`NibabelIO`, `NibabelIOWithReorient`, `SimpleITKIO` and `SimpleITKIOWithReorient` return the same arrays and properties
as before, bit for bit, but make fewer full-size copies of the image on the way. Reading a 512 x 512 x 1940 CT (int16
with scl_slope / scl_inter; 1.9 GB as float32) used to raise the peak memory by 7.6 GB with either nibabel reader. Now
it is 2.9 GB, and the read is about 10 % faster. With the SimpleITK readers it went from 5.7 GB (`SimpleITKIO`) and
7.6 GB (`SimpleITKIOWithReorient`) to 4.7 GB, which is the peak of SimpleITK's own `ReadImage` for this file.

- The nibabel readers no longer create `get_fdata()`'s float64 image. They read a stored image once in its stored dtype,
  reorient it as a view and convert it to float32 in small blocks, with nibabel's own scaling in float64.
- `read_nibabel_images` does not fill the `get_fdata()` cache of the images it is given, so an image you keep does not
  hold a float64 copy afterwards. It checks shapes, affines and spacings before it reads any voxels.
- The SimpleITK readers take views of the ITK images' buffers instead of copying them. `SimpleITKIOWithReorient`
  reorients a 3d image as a view of its buffer and takes the geometry from `DICOMOrient` applied to a one-byte stand-in,
  instead of reorienting a copy.

## `nnUNetPredictor` no longer turns on `torch.backends.cudnn.benchmark`

Creating an `nnUNetPredictor` for a CUDA device used to set `torch.backends.cudnn.benchmark = True` for the whole
process. It now leaves the setting alone. cuDNN's algorithm search took 1.2 s and 2.2 GB of extra device memory on the
first case of a 3d ResEnc model (192^3 patches, RTX 4090) and made the following cases about 1 % faster, so it only
paid off over a few dozen cases. The algorithms it picks, and with them the predictions, can also differ between runs.
To get the old behaviour, set `torch.backends.cudnn.benchmark = True` yourself. Training (`nnUNetv2_train`) still
enables it, so the final validation is unaffected.

## `nnUNetPredictor` keeps a single model's weights loaded

`predict_logits_from_preprocessed_data` (and everything that predicts through it, such as `predict_from_files` and
`predict_single_npy_array`) used to load the state dicts in `list_of_parameters` into the network for every case, even
with a single fold. It now loads a state dict only if the network does not hold it already: it remembers which state
dict object it loaded into which network module. Fold ensembles still load every fold for every case, and replacing
`predictor.network` or `predictor.list_of_parameters` loads the weights again, as before. Predictions are unchanged.

What is different: if your code changes the network's weights or buffers in place between predictions, the next case
no longer resets them to `list_of_parameters`, and changes made in place to the tensors of a state dict in
`list_of_parameters` are no longer loaded. Call `predictor.network.load_state_dict(...)` yourself in that case.

## Inference preprocessing can skip the nonzero mask (`return_seg=False`)

`DefaultPreprocessor.run_case` and `run_case_npy` take a new argument `return_seg` (default `True`, which changes
nothing). nnU-Net's own inference code passes `return_seg=False` when no segmentation of a previous stage is
preprocessed along: the segmentation that would only hold the nonzero mask is then not resampled and `None` is returned
in its place, and the mask is not built at all unless the normalization needs it. Data and properties are identical.

- Custom preprocessors whose `run_case` / `run_case_npy` do not take `return_seg` are called as before.
- A custom preprocessor that overrides `_normalize` always gets the mask.
- Custom normalization schemes always get the mask, as before. If your scheme's `run()` looks at `seg` only when
  `use_mask_for_norm` is set (like all of nnU-Net's own schemes), set `uses_seg_only_if_use_mask_for_norm = True` on
  the class to let inference skip it. Subclasses do not inherit this setting.

## Training loop: fused SGD, step outputs stay on the GPU, progress.png at most once a minute

Three changes make every training iteration cheaper on the host. Training results are unchanged: fused SGD computes
the same update as the foreach SGD it replaces, and the logged training loss is the same mean of the same values.
The gain is largest where the host and not the GPU limits the speed (small patches or networks, fast GPUs, slow CPUs).

- **`configure_optimizers` builds fused SGD on CUDA** (`fused=True`, if the installed torch has it), with its momentum
  buffers initialised to zero (`zero_missing_momentum_buffers`). Other devices keep foreach SGD. Custom
  `configure_optimizers` are not affected.
- **`load_checkpoint` keeps the optimizer implementation that `configure_optimizers` built.**
  `Optimizer.load_state_dict` also restores the `fused` / `foreach` flags stored in a checkpoint; nnU-Net now puts
  back the ones of its own optimizer (`_load_optimizer_state`). Trainings started before this change continue with
  `--c` on fused SGD. An override of `load_checkpoint` that calls `self.optimizer.load_state_dict(...)` itself should
  call `self._load_optimizer_state(...)` instead: continuing a foreach checkpoint with fused SGD otherwise fails in
  the first step (`AssertionError` in `GradScaler.step`).
- **`train_step` and `validation_step` return their outputs as detached tensors on the training device** (the loss;
  `tp_hard`, `fp_hard`, `fn_hard` of the validation step), no longer as numpy arrays, so that the host does not wait for
  the GPU in every iteration. `run_training` moves an epoch's outputs to the host at once (`outputs_to_host`, one
  transfer per key), so `on_train_epoch_end` and `on_validation_epoch_end`, and overrides of them, get the same numpy
  arrays as before. Only code that calls the steps itself and reads their outputs gets tensors: a custom `run_training`
  should pass them through `outputs_to_host` too (`collate_outputs` accepts tensors as well). Step overrides that
  return numpy arrays keep working.
- **progress.png is written at most every `self.plot_progress_every_s` seconds** (default 60), and always after the
  first epoch of a run, after the last one and before an exit on a termination signal. Plotting takes 0.4 - 1.2 s per
  epoch and grows with the number of epochs. `self.plot_progress_every_s = 0` restores a plot after every epoch.
- **The exit on a termination signal (SIGUSR1) stops the data augmentation workers first** (`_shutdown_dataloaders`,
  which `on_train_end` uses as well). Before, the workers were killed under the augmenters' results threads, which
  printed "One or more background workers are no longer alive" tracebacks although the exit was clean.

## `checkpoint_best` is written through `_maybe_save_checkpoint_best`

`on_epoch_end` writes `checkpoint_best` through the new method `_maybe_save_checkpoint_best`, with the same rule as
before (a new best EMA pseudo Dice). A trainer that wants only some epochs to compete for `checkpoint_best` overrides
that method instead of copying `on_epoch_end`. Trainers that override `on_epoch_end` are not affected.

## DDP: `oversample_foreground_percent` is the value for the whole batch again after `_set_batch_size_and_oversample`

Under DDP, `_set_batch_size_and_oversample` used to overwrite `oversample_foreground_percent` with the share of the
current rank. A trainer that called it a second time (for example after changing the batch size) then split that
share again, and the fraction of foreground-forced samples changed. `oversample_foreground_percent` is now a property:
setting it sets the value for the whole batch, and after the split reading it returns the rank's share, as before.
Every call splits the batch's value, and setting the attribute again discards the share. Nothing changes for trainers
that call the method once (`initialize` does) or that set the attribute and then call it. A subclass that defines
`oversample_foreground_percent` as a class attribute replaces the property, and under DDP the split then raises an
`AttributeError`. Set it in `__init__` instead (`nnUNetTrainer.__init__` overrode such a class attribute before, too).

## Checkpoints are safetensors files now; `.pth` checkpoints are still read

nnU-Net writes `checkpoint_final`, `checkpoint_best` and `checkpoint_latest` as `.safetensors` instead of `.pth`. A
`.pth` is a pickle, and `torch.load(..., weights_only=False)` runs any code the file contains; a safetensors file is a
JSON header plus raw tensor bytes. The checkpoint holds the same dict as before (network weights, optimizer state,
logging, init args, ...): tensors are stored as tensors, shared ones once, and everything else as typed JSON, so
loading returns the same values with the same types. `nnunetv2/utilities/checkpoints.py` describes the format.

- **`checkpoint_final` no longer contains `optimizer_state` and `grad_scaler_state`.** Training never continues from
  it, and the optimizer state is as large as the weights. Continuing a finished training for more epochs therefore
  starts with a fresh optimizer (nnU-Net prints a warning). `checkpoint_best` and `checkpoint_latest` keep everything.
- **Old checkpoints keep working.** Everything that reads a checkpoint (inference, `--c`, `--val`, `--val_best`,
  `-pretrained_weights`, export) reads both formats. `.pth` files are loaded with a restricted unpickler (see
  "No pickles" above). A checkpoint name
  finds the file with the other extension if the named one does not exist, so the new default
  `-chk checkpoint_final.safetensors` finds the `checkpoint_final.pth` of an old model.
- **Continuing an old training** loads its `.pth`. Whenever the trainer then writes `X.safetensors`, it deletes the
  `X.pth` next to it, the checkpoint the new file replaces.
- **`nnUNetv2_convert_checkpoints_to_safetensors -i FOLDER`** converts the `.pth` checkpoints of finished trainings
  below `FOLDER`, verifies each new file against the `.pth`, and deletes the `.pth` unless `--keep_pth` is set.
  `checkpoint_final` loses its optimizer state on the way.
- nnU-Net versions before this change cannot read `.safetensors` checkpoints.

What custom trainers and scripts need to know:

- `save_checkpoint(filename)` writes `<name>.safetensors`, whatever extension `filename` has, and nnU-Net itself now
  passes `.safetensors` names. An override that calls `torch.save(checkpoint, filename)` therefore writes a pickle
  with a `.safetensors` name, which nnU-Net refuses to load (the error says how to rename it). Old:
  `torch.save(checkpoint, filename)`. New: `save_checkpoint_file(checkpoint, filename)` from
  `nnunetv2.utilities.checkpoints`.
- An override of `load_checkpoint` that calls `torch.load(filename, ...)` cannot read the new files. Old:
  `torch.load(filename, map_location=self.device, weights_only=False)`. New:
  `load_checkpoint_file(filename, map_location=self.device)`, which reads both formats and, like everything else,
  finds the file with the other extension if the named one does not exist. Expect `optimizer_state` and
  `grad_scaler_state` to be missing in `checkpoint_final`.
- Scripts that open checkpoints with `torch.load` should use `load_checkpoint_file` as well. `torch.load` cannot read
  a `.safetensors` file.
- A checkpoint can only hold plain data: tensors, numpy scalars and arrays, `None`, `bool`, `int`, `float`, `str`,
  lists, tuples, dicts, `torch.device` and `torch.dtype`. That covers everything `nnUNetTrainer` stores. A custom
  trainer whose `__init__` arguments (they are stored as `init_args`) or whose modules' `get_extra_state()` hold other
  objects fails when it writes its first checkpoint, `checkpoint_best` after epoch 1, with a `ValueError` naming
  the entries. Under DDP every rank raises it: `save_checkpoint` builds the checkpoint on all ranks and the ones that
  do not write check that it can be stored, so the job ends instead of leaving ranks waiting for one that crashed.

## The compound loss is compiled as a whole, and `_build_loss` picks its loss classes from class attributes

`nnUNetTrainer._build_loss` used to compile only the dice term (`loss.dc = torch.compile(loss.dc)`); it now
compiles the whole compound loss. The dice and the CE both start from the same logits (softmax vs
log_softmax), so one graph lets inductor share that work and lets AOTAutograd recompute instead of saving.
Measured on a 4090 at 119 classes / 128^3 / bs 2 / AMP, fwd+bwd peak over the inputs and time for the
compound loss: **6.07 GiB / 38.2 ms with only `loss.dc` compiled, 3.78 GiB / 18.9 ms compiled as a whole**
(eager: 9.30 GiB / 77.6 ms). At 160^3 the same change measured -35 % peak and 1.65x; on a 14 class
3d_fullres it is 0.59 -> 0.39 GiB.

**This changes results very slightly, in a direction that is an improvement.** The dice term is
bit-identical. Eager `F.cross_entropy` under autocast dispatches the fused ATen kernel, which is not
autocast-listed, so its internal `log_softmax` runs in fp16; `torch.compile` decomposes it and the
`log_softmax` gets the fp32 treatment, which is 4.3x closer to an fp64 reference. The memory saving and the
accuracy change have the same cause and cannot be separated. Magnitude: ~1e-7 relative on the loss, about
one ulp on the fp16 gradient.

**Checked against Dice, not only against the loss.** The previous and the new wiring were trained from scratch
against each other on 8 datasets (ResEnc-L, fold 0, 1000 dense epochs, everything else identical): mean
difference **-0.14 Dice points, sd 0.53, p = 0.48, 95 % CI -0.59 .. +0.31**, 3 better / 5 worse. That bounds
any systematic shift well under ±0.6 points. End to end the change is worth ~1 % on few-class datasets and
**11 % on a 127 class one**, which is where the loss is a large part of the step.

`nnUNetTrainer` also gained two class attributes, **`dice_class`** and **`dc_and_ce_class`**, which
`_build_loss` instantiates instead of naming `MemoryEfficientSoftDiceLoss` / `DC_and_CE_loss` directly. The
defaults reproduce the previous behaviour exactly. They exist so a mixin can swap the loss implementation
without overriding `_build_loss` - see `ChunkedLossMixin`
(`variants/loss/nnUNetTrainer_chunkedLoss.py`), which selects the batch-chunked CE and dice needed once
`batch * num_classes * voxels` reaches PyTorch's int32 indexing limit in the `nll_loss2d` backward. If your
trainer overrides `_build_loss`, nothing changes; if you want the swap to reach it, read the attributes.

With compilation on, the compound loss that `_build_loss` returns (or wraps in `DeepSupervisionWrapper`) is now the
compiled module (`torch._dynamo.OptimizedModule`) instead of the `DC_and_CE_loss` itself, whose `dc` used to be
the compiled part. Attribute access is forwarded to the loss, but `isinstance` checks have to look at
`._orig_mod`.

## The online evaluation no longer builds a one-hot

For softmax training, `nnUNetTrainer.validation_step` computed the green line by scattering the argmax into
a `(b, num_classes, *patch_size)` one-hot and handing that to `get_tp_fp_fn_tn`. That one-hot is ~3.3 GB at
118 classes / 192^3 / bs 2, before `get_tp_fp_fn_tn` allocates on top, and it was the memory ceiling of the
validation step on datasets with many classes. It is replaced by **`get_tp_fp_fn_from_argmax`**
(`nnunetv2/training/loss/dice.py`), which accumulates the `(num_classes, num_classes)` confusion matrix over
(prediction, target) in one pass - 133 KB at 129 classes. It is exactly equivalent, including the ignore
label; region-based training is untouched and still uses `get_tp_fp_fn_tn`. Tests:
`nnunetv2/tests/test_online_evaluation.py`.

`on_validation_epoch_end` now wraps the Dice division in `np.errstate` instead of letting it warn. A class
absent from both prediction and target still gives `0/0 = nan` and is still dropped by the `np.nanmean`, so
`mean_fg_dice` is unchanged - only the warning spam is gone. Custom trainers that read
`dice_per_class_or_region` should keep expecting `nan` there. For softmax training, `tp_hard`, `fp_hard` and
`fn_hard` are now integer counts (int64) instead of floats, with the same values.

## Segmentation resampling: ties are broken differently, and the memory efficient branch is now the default

`resample_torch_simple` and `resample_torch_fornnunet` resample a segmentation by interpolating each
label's indicator and picking a winner per voxel. So do `resample_data_or_seg` and its two wrappers on
the default (non-torch) path, by way of batchgenerators' `resize_segmentation`; they take the same new
`seg_tiebreak` argument, with the same default. Whenever an axis is resampled by an even integer
factor, every boundary voxel is an exact 50/50 tie between two labels - in plane (512 -> 256) just as
much as out of plane. On the torch path those ties used to be resolved by `argmax`, which always returns
the first maximum and therefore always picked the **smallest** label, i.e. background for a normal
segmentation. That eroded foreground systematically and annihilated structures one voxel thick.

nnU-Net now requires **batchgenerators >= 0.25.5** (`resize_segmentation` gained `seg_tiebreak` in 0.25.4,
and 0.25.5 makes it handle an empty segmentation again), and **batchgeneratorsv2 >= 0.3.6**, whose
`SpatialTransform` changes the augmented segmentations every training sees in two ways:

- **The same tie-break**, `seg_tiebreak='nearest'`. nnU-Net passes `bg_style_seg_sampling=False`, whose ties
  used to go to the smallest label. Exact ties are rarer here than in preprocessing (about one voxel in a
  million under random rotation and scaling), but they are not zero.
- **Segmentations are padded with the padding label, then resampled**, so they end at the outer edge of the
  border pixels, like the image. A rotated or scaled patch that reaches past the loaded crop used to cut
  labels half a pixel short there. Under nnU-Net's settings (`border_mode_seg='constant'`,
  `padding_value_seg=-1`) this turns -1 (later background) into the real label at crop edges: 0.64 % of the
  voxels of a patch that is both rotated and scaled, none in a patch that stays inside the crop.

Custom trainers that build their own `SpatialTransform` get both changes. `seg_tiebreak='lowest'` restores
the old tie direction; the padding change has no switch. `bg_style_seg_sampling` now defaults to `False`
there, which gives the same output as `True` and is faster.

Two new defaults:

- **`seg_tiebreak='nearest'`** (new parameter). Undecided voxels now take the nearest neighbour label,
  which is the decision the separate-z path already made and is symmetric in the labels - provided it is
  one of the tied labels. Where three or more labels meet in 3D it can be a label that lost, and such a
  voxel keeps the smallest of the tied labels instead. `'lowest'` and
  `'highest'` keep the smallest or the largest label instead; all three are accepted on both paths, and an
  unknown value is rejected up front.
- **`memefficient_seg_resampling=True`**. The two seg implementations are now bit-identical, so this
  is purely a time/memory trade: the previous default scores all labels into one
  `n_labels x voxels x 2` byte buffer, this one holds a single running score. It is also the faster of
  the two now. Measured on CPU with `seg_tiebreak='nearest'`, upsampling 128x256x256 to 160x320x320:
  1.5x faster at 3 labels at the same peak memory, 2.8x faster at 20 labels (peak RSS 2.3 GB -> 0.9 GB),
  and 2.4x faster at 100 labels from 96x192x192 (7.3 GB -> 0.9 GB). Downsampling 200x512x512 to
  100x256x256 it is 1.2x faster at 3 labels and 2.3x at 20. It handles every interpolation mode
  `F.interpolate` does.

**This changes preprocessed segmentations**, and with them what a model is trained on. Exported
predictions of a single-stage configuration are not affected: they are resampled as probabilities and only
argmaxed afterwards. The cascade is affected at inference: the low resolution stage's prediction is
resampled to the full resolution grid as a segmentation, with this code, and fed to the next stage. Measured
over 100 segmentations from 18 datasets, roundtripping each through its target grid and back: mean
foreground Dice +0.010 at an even integer factor on the anisotropic axis (+0.012 at 4x, +0.005 in plane),
foreground volume ratio 0.912 -> 0.998, and +0.027 Dice on structures under 1000 voxels. Where no exact
ties occur - odd factors, and most real target spacings - the two are identical or within 0.0002 Dice.

Plans files do **not** pin `seg_tiebreak` and will therefore pick up the new tie-break. Plans from the
torch planners do pin `memefficient_seg_resampling`, so they keep the value they were created with; the
default planners' plans resample with `resample_data_or_seg_to_shape`, which has no such option. To get the
old results back, set `"seg_tiebreak"` in `resampling_fn_seg_kwargs` of your plans file:

- **torch planners**: `"lowest"`. Together with `"memefficient_seg_resampling": false` - what older plans
  files already say - this reproduces the old results bit for bit.
- **default planners** (`nnUNetPlans`, the ResEnc presets): `"highest"` is the closest, but nothing
  reproduces the old results exactly, because what they did was a bug. The old code compared each label
  against 0.5 rather than against the other labels, and left voxels that no label claimed at 0 (see
  below). Where no voxel went unclaimed, `"highest"` gives the old result at all but very rare voxels:
  floating-point rounding can let two labels both reach 0.5 with slightly different scores, and there the
  old code took the larger label while the argmax takes the higher score.

The `memefficient_seg_resampling` branch also had a bug worth knowing about if you ever enabled it: it
assigned labels with `interp > 0.5`, so a voxel no label claimed kept the zero the result was
initialized with. With labels `{1, 2}` that produced a 0 that does not occur in the input at all.

The default path had that same bug, in batchgenerators rather than here (fixed in 0.25.4). It bit harder
there: `resize_segmentation` defaults to spline order 3, and skimage's `clip=True` breaks the sum-to-one
property that the 0.5 threshold relies on, so on random four-label 2d data 6.2 % of output voxels had no
label at 0.5 or above. Ties among the labels that did pass 0.5 went to the **largest** label, not the
smallest, because the loop assigned in ascending label order and the last writer won - the opposite
direction from the bug above, and the reason the default path did not show the same foreground erosion.
The separate-z pass along the anisotropic axis did the same thing in nnU-Net itself whenever `order_z` was
not 0. All of these now take the per-voxel argmax with `seg_tiebreak`. The default plans use `order_z=0`
for segmentations, and that pass is unchanged.

`seg_tiebreak` is keyword-only everywhere, so it can be reordered later without breaking positional
callers.

`resample_torch_fornnunet` now honours its `mode` argument when it does not resample separately along z.
It used to drop it there and always interpolate linearly. No shipped planner sets `mode`, so this only
changes plans files that set it in their resampling kwargs.

## DDP: `do_split` must be called by all ranks

In DDP, `nnUNetTrainer.do_split` now lets only global rank 0 read or create `splits_final.json` and broadcasts the
splits to the other ranks (`dist.broadcast_object_list`). Previously every rank could create the file at the same
time, and a rank could read a file that another rank was still writing. Because of the broadcast, `do_split` is now a
collective: if a custom trainer calls it on some ranks only (for example inside `if self.global_rank == 0:`), the job
hangs. Call it on all ranks. Trainers that override `do_split` entirely are not affected.

## 2D TIFF predictions use PackBits; `.tiff` may select NaturalImage2DIO

`NaturalImage2DIO.write_seg` now writes `.tif` / `.tiff` predictions with PackBits via `tifffile` instead of uncompressed `skimage.io.imsave`. Pixel values and dtypes are unchanged (still lossless). PNG/BMP writes and `Tiff3DIO` (zlib) are unchanged. Downstream tools that digest the raw TIFF byte stream (not just the label map) will see a different container.

`NaturalImage2DIO` also claims `.tiff` and is listed before `Tiff3DIO`. With an example file, registry selection still falls through to `Tiff3DIO` for non-RGB 3D volumes. Calling `determine_reader_writer_from_file_ending('.tiff', None)` (no example file) now returns `NaturalImage2DIO` instead of `Tiff3DIO`; pass an example file when you need 3D disambiguation.

## Multi-node DDP: `local_rank` is no longer the rank you want for file writes

nnU-Net now supports DDP across several nodes (see [Multi-GPU training](multi_gpu_training.md)). To make that work,
`nnUNetTrainer` distinguishes three quantities where it previously only had `self.local_rank`:

| attribute | meaning |
| --- | --- |
| `self.local_rank` | index of this process **within its node**. This is the CUDA device index. |
| `self.global_rank` | index of this process **within the whole job**. Exactly one process in the job has 0. |
| `self.world_size` | number of processes in the job |
| `self.local_world_size` | number of processes on this node |

On a single node `local_rank == global_rank`, so nothing changes. Across nodes they differ, and **every check that
decides who writes to `nnUNet_results` must use `global_rank`** — there is one `local_rank == 0` per node, and on a
shared filesystem they would all write the same log file, checkpoints and progress plot. All in-tree trainers were
converted. If you maintain a custom trainer, replace `if self.local_rank == 0:` with `if self.global_rank == 0:`
wherever it guards output, and keep `local_rank` only where you mean the GPU.

`AllGatherGrad` (`nnunetv2.utilities.ddp_allgather`) is deprecated and will be removed in a future release.
nnU-Net's losses now use `AllReduceGrad` (`nnunetv2.utilities.ddp`), which computes the same forward and
backward while moving `world_size` times less data: `AllGatherGrad.apply(x).sum(0)` is exactly
`AllReduceGrad.apply(x)`. Importing `AllGatherGrad` still works but raises a `DeprecationWarning`.

# What is different in v2?

- We now support **hierarchical labels** (named regions in nnU-Net). For example, instead of training BraTS with the
'edema', 'necrosis' and 'enhancing tumor' labels you can directly train it on the target areas 'whole tumor',
'tumor core' and 'enhancing tumor'. See [here](region_based_training.md) for a detailed description + also have a look at the
[BraTS 2021 conversion script](../nnunetv2/dataset_conversion/Dataset137_BraTS21.py).
- Cross-platform support. Cuda, mps (Apple M1/M2) and of course CPU support! Simply select the device with
`-device` in `nnUNetv2_train` and `nnUNetv2_predict`.
- Unified trainer class: nnUNetTrainer. No messing around with cascaded trainer, DDP trainer, region-based trainer,
ignore trainer etc. All default functionality is in there!
- Supports more input/output data formats through ImageIO classes.
- I/O formats can be extended by implementing new Adapters based on `BaseReaderWriter`.
- The nnUNet_raw_cropped folder no longer exists -> saves disk space at no performance penalty. magic! (no jk the
saving of cropped npz files was really slow, so it's actually faster to crop on the fly).
- Preprocessed data and segmentation are stored in different files when unpacked. Seg is stored as int8 and thus
takes 1/4 of the disk space per pixel (and I/O throughput) as in v1.
- Native support for multi-GPU (DDP) TRAINING.
Multi-GPU INFERENCE should still be run with `CUDA_VISIBLE_DEVICES=X nnUNetv2_predict [...] -num_parts Y -part_id X`.
There is no cross-GPU communication in inference, so it doesn't make sense to add additional complexity with DDP.
- All nnU-Net functionality is now also accessible via API. Check the corresponding entry point in `setup.py` to see
what functions you need to call.
- Dataset fingerprint is now explicitly created and saved in a json file (see nnUNet_preprocessed).

- Complete overhaul of plans files (read also [this](explanation_plans_files.md):
  - Plans are now .json and can be opened and read more easily
  - Configurations are explicitly named ("3d_fullres" , ...)
  - Configurations can inherit from each other to make manual experimentation easier
  - A ton of additional functionality is now included in and can be changed through the plans, for example normalization strategy, resampling etc.
  - Stages of the cascade are now explicitly listed in the plans. 3d_lowres has 'next_stage' (which can also be a
  list of configurations!). 3d_cascade_fullres has a 'previous_stage' entry. By manually editing plans files you can
  now connect anything you want, for example 2d with 3d_fullres or whatever. Be wild! (But don't create cycles!)
  - Multiple configurations can point to the same preprocessed data folder to save disk space. Careful! Only
  configurations that use the same spacing, resampling, normalization etc. should share a data source! By default,
  3d_fullres and 3d_cascade_fullres share the same data
  - Any number of configurations can be added to the plans (remember to give them a unique "data_identifier"!)

Folder structures are different and more user-friendly:
- nnUNet_preprocessed
  - By default, preprocessed data is now saved as: `nnUNet_preprocessed/DATASET_NAME/PLANS_IDENTIFIER_CONFIGURATION` to clearly link them to their corresponding plans and configuration
  - Name of the folder containing the preprocessed images can be adapted with the `data_identifier` key.
- nnUNet_results
  - Results are now sorted as follows: DATASET_NAME/TRAINERCLASS__PLANSIDENTIFIER__CONFIGURATION/FOLD

## What other changes are planned and not yet implemented?
- Integration into MONAI (together with our friends at Nvidia)
- New pretrained weights for a large number of datasets (coming very soon))


[//]: # (- nnU-Net now also natively supports an **ignore label**. Pixels with this label will not contribute to the loss. )

[//]: # (Use this to learn from sparsely annotated data, or excluding irrelevant areas from training. Read more [here]&#40;ignore_label.md&#41;.)
