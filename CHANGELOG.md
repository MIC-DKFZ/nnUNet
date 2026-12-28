# Changelog

This file lists the changes in each release of nnU-Net v2 that matter to users. These are new features and commands,
changed defaults and behaviour, removed features, new requirements and notable bug fixes. Code that subclasses or
imports nnU-Net (custom trainers, readers, preprocessors and scripts) may need more detail when it is updated. That
detail is in [Changes that affect custom trainers](documentation/changes-for-custom-trainers.md), and the entries below link to it.

The dates are the dates of the release tags.

## 2.9.3 (unreleased)

### Added

- Custom trainers can load weights or freeze layers in the new method `nnUNetTrainer._on_network_built` instead of
  copying `initialize`. See [Changes that affect custom trainers][ct-pretrained].
- The documentation explains when to train without left/right mirroring and which trainer to use for it (GitHub PR #3127).
  See [Left and right structures](documentation/how-to/train-models.md#left-and-right-structures).
- `nnUNetv2_evaluate_folder` and `nnUNetv2_evaluate_simple` also compute the 95th percentile Hausdorff distance (HD95)
  and the normalized surface Dice (NSD) with `--surface_metrics`. The tolerance of the NSD is 1 mm unless you set
  `-nsd_tolerance`. Without the flag nothing changes.

### Changed

- `PretrainedTrainer`, `PretrainedTrainer_Primusx`, `DynamicPretrainedTrainer` and the trainers derived from them now use
  `nnUNetTrainer.initialize`. Trainings do not change, but their hyperparameters are now sent to W&B as well.

### Fixed

- `ZScoreNormalization` with `target_dtype=np.float16` overflowed and returned only zeros for images with typical MRI
  intensities (GitHub PR #3131). nnU-Net itself normalizes in float32, so this affected only custom code.
- `nnUNetv2_find_best_configuration` crashed or could select a worse model if a label of `dataset.json` occurred in none
  of the evaluated cases (GitHub PR #3124). It now skips such labels when it ranks the models and when it decides about
  keeping only the largest foreground component. `summary.json` does not change.
- Multi-GPU training without `torch.compile` crashed in the second iteration with `nnUNetTrainerCELoss`,
  `nnUNetTrainerDiceLoss`, `nnUNetTrainerDiceCELoss_noSmooth` and the TopK loss trainers (GitHub PR #3125). Custom
  trainers that set the last deep supervision weight to 0 have the same problem, see
  [Changes that affect custom trainers][ct-ds-weights].
- Preprocessing a ResEnc plan with `-overwrite_target_spacing` or another `-preprocessor_name` replaced the preprocessed
  2d and 3d_fullres data of `nnUNetPlans` without a warning, even with `-overwrite_plans_name` (GitHub PR #3126). Such
  plans now get their own data folder, `<plans_name>_<configuration>`. Existing plans files do not change. If you used
  these options, plan and preprocess again, and preprocess `nnUNetPlans` again if you still use it. See
  [Changes that affect custom trainers][ct-resenc-data].
- The documentation showed the spacing file of a 3D TIFF in the wrong order (GitHub PR #3128). The order is z, y, x, for
  example `[80.0, 7.6, 7.6]`. If you followed the old example, correct your files, then plan and preprocess again.
- `nnUNetv2_predict_from_modelfolder` (GitHub PR #3129), `nnUNetv2_predict_streaming` and `nnUNetv2_hub predict` ignored
  the environment variables `nnUNet_npp` and `nnUNet_nps`. Like `nnUNetv2_predict`, they now use them as the default
  number of processes for preprocessing and segmentation export. `-npp` and `-nps` still take precedence.
- Preprocessing and prediction crashed for images that are thinner than half a voxel of the target spacing along an axis,
  for example a single 1 mm slice with a target spacing of 3 mm (GitHub PR #3130). Resampling now keeps at least one voxel
  per axis.

## 2.9.2 (2026-12-23)

### Requirements

- torch 2.16 is supported. This needs `dynamic-network-architectures>=0.4.5` and `timm>=1.0.25`. The results of Primus
  models do not change with the newer versions.

### Fixed

- In 2.9.0 and 2.9.1, `nnUNetv2_hub predict` could replace an input image with its segmentation, for example with
  `-i ct.nii.gz -o .` (GitHub issue #3111). It now stops before it writes anything if an output would overwrite an
  input or if two cases would be written to the same file. `HubModel.predict` and `predict_batch` do the same.
- `nnUNetv2_hub predict --classic --save_probabilities` now keeps the `<case>_properties.json` files. Without them, the
  probabilities could not be ensembled (GitHub PR #3120).
- `convert_labelmap_to_one_hot` put labels into the wrong channels for torch tensors if the labels were not
  0, 1, 2, ... (GitHub PR #3119). nnU-Net only calls it with numpy arrays, so this affected only custom code.
- `nnUNetTrainerDiceLoss` did not support the ignore label: training crashed with labels and optimized a wrong loss with
  regions. The loss of `nnUNetTrainerCELoss` was NaN if a deep supervision output had no annotated voxels
  (GitHub PR #3122). Without an ignore label nothing changes.

## 2.9.1 (2026-12-22)

### Requirements

- torch must be older than 2.16 for now. With torch 2.16, which came out on the same day as nnU-Net 2.9.0, only the
  default `nnUNetTrainer` could be loaded. Training and prediction with any other trainer, also with models from the
  model hub, stopped with `module 'torch.jit' has no attribute 'interface'`. With nnU-Net 2.9.0,
  `pip install "torch<2.16"` solves this as well.

### Added

- Models trained on in-house or other non-public data can be published on the model hub with
  `nnUNetv2_hub package --private-data`. You decide whether the predictions of the cross-validation are published as
  well or only the results averaged over the cases. See
  [Publish models on the model hub](documentation/how-to/publish-models-on-the-model-hub.md).

### Changed

- Multi-GPU trainings started with `nnUNetv2_train -num_gpus X` start faster, because their data augmentation workers
  are now forked as in a single-GPU training. With 2 GPUs this took 2 s instead of 13 s in our test.
- The online validation during training computes its Dice faster on CUDA. The values do not change.

### Fixed

- With numpy 1.25 or 1.26 and torch 2.6 or newer, nnU-Net 2.9.0 could not load any `.pth` checkpoint, so prediction
  with models of older versions failed (GitHub PR #3113).
- With an ignore label, `TopKLoss` counted ignored voxels, whose loss is 0, so with sparse annotations the loss was far
  too small (GitHub issue #3114). It now takes the top k percent of the annotated voxels. This changes training with
  `nnUNetTrainerTopk10Loss`, `nnUNetTrainerTopk10LossLS01` and `nnUNetTrainerDiceTopK10Loss` on such datasets.
- 2D images stored as 3D files with a single slice are now always planned as 2D data (GitHub PR #3101). Where the slice
  axis was not the first one, the 2d patch size was one pixel wide, such as `[80, 1]`, and a 3d_fullres was planned as
  well. In 2.9.0 this also affected sagittal and coronal slices that 2.8.1 planned correctly, because images are now
  reoriented to RAS. If your 2d patch size contains a 1, plan and preprocess the dataset again. See
  [2D data][ct-2d-data].
- Streaming inference with several folds of a 3D model on CUDA held every weight several times in memory, 7.1 GB instead
  of 1.9 GB for five folds of a ResEnc L (GitHub issue #3116). Predictions do not change.
- `nnUNetv2_export_model_to_zip` never exported `inference_instructions.txt`, and `inference_information.json` only for
  datasets with ensembles. Both are now in the zip if `nnUNetv2_find_best_configuration` wrote them (GitHub PR #3109).
- Experiment planning crashed with `nnUNet_n_proc_DA=0`, the setting for training without augmentation worker processes
  (GitHub issue #3103).
- Preprocessing no longer goes back to resampling one label at a time when a case has many labels and many label
  boundaries, such as low resolution CT with 100 labels (batchgenerators GitHub issue #153). On such cases the
  segmentation is resampled 3 to 13 times faster with the default plans. The preprocessed data does not change.
- `nnUNetv2_ensemble` now stops with an error if an input folder has no `.npz` files, for example because the prediction
  ran without `--save_probabilities`. Before, it wrote an output folder without segmentations and reported no error
  (GitHub PR #3118).

## 2.9.0 (2026-12-17)

### Requirements

- Python 3.11 or newer (was 3.10). nnU-Net now requires blosc2 4.15, which has no builds for Python 3.10.
- New dependencies are `safetensors>=0.7.0` for checkpoints, `huggingface_hub>=0.34` and `pyyaml` for the model hub,
  and `timm>=1.0` for fine-tuning Primus models from nnssl checkpoints.
- Higher minimum versions of `blosc2>=4.15.0`, `acvl-utils>=0.2.8`, `batchgenerators>=0.25.6` and
  `batchgeneratorsv2>=0.3.10`.
- The `intel_macos` extra now constrains torch and numpy on macOS only. Before, resolvers that solve all extras
  together could hold torch at 2.2 on other platforms as well.

### Added

- **Model hub.** The new command `nnUNetv2_hub` finds pretrained nnU-Net models on Hugging Face, downloads them and runs
  them, from the command line or from Python. It can also show a segmentation on top of its image. You can package,
  upload and register your own models with it. Loading a hub model runs no code from the model repository. See
  [Use pretrained models from the model hub](documentation/how-to/use-the-model-hub.md) and
  [Publish models on the model hub](documentation/how-to/publish-models-on-the-model-hub.md).
- **Streaming inference** with `nnUNetv2_predict_streaming` and `nnUNetPredictorStreaming`. It predicts, resamples to
  the original image grid and computes the segmentation in one pass along the image. The full probability volume is
  never held in memory, which matters for models with many classes on large images. Where streaming can follow the
  resampling of the plans, its segmentations match those of `nnUNetv2_predict` up to floating point rounding at label
  boundaries. `--save_probabilities` writes the probabilities as compressed blosc2 files. Cascades are not supported.
  See [Streaming inference](documentation/how-to/run-inference-streaming.md).
- **Streaming final validation.** `nnUNetTrainer_SV` and the other `_SV` trainers run the final validation through the
  streaming predictor. The standard final validation can run out of RAM with many classes on large images. See
  [streaming final validation][ct-sv].
- **Progressive growing of patch size.** `nnUNetTrainer_PGPS` and related trainers start with small patches and grow
  them during training, following [PGPS-Efficiency](https://arxiv.org/abs/2510.23241). See [PGPS trainers][ct-pgps].
- **Fine-tuning from nnssl checkpoints.** `nnUNetv2_preprocess_like_nnssl`, `nnUNetv2_plan_like_dynamic` and
  `nnUNetv2_train_pretrained` fine-tune models that were pretrained with [nnssl](https://github.com/MIC-DKFZ/nnssl).
  See [Finetuning from nnssl checkpoints](documentation/finetuning_from_nnssl_checkpoints.md).
- **Multi-node training.** DDP training now also works across several nodes, started with `torchrun`. See
  [Multi-GPU training](documentation/multi_gpu_training.md).
- **Graceful stop.** When a training process receives `SIGUSR1`, nnU-Net finishes the current epoch, writes
  `checkpoint_latest` and exits. `--c` continues from there. Under DDP one signalled process stops the whole job. This
  is not available on Windows. See [Stopping gracefully][graceful-stop].
- `nnUNetv2_convert_checkpoints_to_safetensors` converts the `.pth` checkpoints of finished trainings to safetensors.
- `nnUNetv2_extract_sampling_locations` builds the store of foreground sampling locations (see Changed).
  `nnUNetv2_plan_and_preprocess` runs it automatically. Run on data preprocessed by an older version, it migrates that
  data in place.
- `nnUNetv2_reorder_labels` gives a trained model new label ids by permuting the output channels of its segmentation
  layers.
- `nnUNetTrainer_chunkedLoss` computes the loss in chunks over the batch. It avoids a CUDA "illegal memory access" when
  batch size, number of classes and patch size together exceed an int32 indexing limit in PyTorch.
- New trainer variants `nnUNetTrainer_onlyMirror01_SV` and `nnUNetTrainer_2epochs`.
- The NIfTI readers can read images that are already in memory (`read_nibabel_images`, `read_sitk_images`). See
  [NIfTI readers][ct-readers].
- Architecture arguments in plans files can be lists of classes, for example one block type per resolution stage.
- Dataset conversion scripts for SPIDER, HiPaS, QUADRA-HC, InsectBrain, CHAOS and LIDC-IDRI. The LIDC-IDRI labels are
  generated from the annotations of the radiologists.

### Changed

- **New datasets are read in RAS orientation.** For .nii.gz, .nrrd, .mha and the other formats SimpleITK reads, the
  default reader is now `SimpleITKIOWithReorient`. It reorients every 3D image to RAS, so all cases of a dataset have
  the same array orientation however they are stored. Before, nnU-Net used the stored array order (`SimpleITKIO`), and
  in datasets with mixed orientations some cases were mirrored or had their axes swapped. Models trained without
  left/right mirroring could then swap left and right. Predictions are written in the orientation of the input.
  Trained models keep the reader named in their plans. Plans made from a dataset fingerprint of an older version keep
  `SimpleITKIO`; extract the fingerprint again (`--clean`) to switch. Set `"overwrite_image_reader_writer":
  "SimpleITKIO"` in dataset.json to keep the old behaviour for a new dataset. `nnUNetv2_ensemble` and
  `nnUNetv2_find_best_configuration` refuse to ensemble models that use different readers. See
  [Supported file formats](documentation/dataset_format.md#supported-file-formats) and [default reader][ct-reorient].
- **Checkpoints are safetensors files.** `checkpoint_final`, `checkpoint_best` and `checkpoint_latest` are written as
  `.safetensors` instead of `.pth`. Old `.pth` checkpoints keep working everywhere. `checkpoint_final` no longer holds
  the optimizer state, so it is about half as large. Continuing a finished training therefore starts with a fresh
  optimizer. nnU-Net versions before 2.9.0 cannot read the new checkpoints. Custom trainers that save or load
  checkpoints with `torch.save` or `torch.load` must be updated, see [checkpoints][ct-checkpoints].
- **nnU-Net writes no pickles.** Case properties are written to `<case>_properties.json` instead of `<case>.pkl`.
  Postprocessing is only written to `postprocessing.json`. Older versions cannot read preprocessed data and
  probability exports written by 2.9.0. See Security below and [no pickles][ct-pickles].
- `nnUNetv2_apply_postprocessing` takes the postprocessing file with `-pp_file`. The old name `-pp_pkl_file` still
  works.
- **Foreground sampling locations** are kept in one compressed store per configuration (in `fg_sampling/`) instead of
  in the properties of every case. On datasets with many classes this saves disk space and data loading time. Data
  preprocessed by an older version keeps working, and nnU-Net says once how to migrate it.
- **Segmentation resampling resolves ties differently.** When an axis is resampled by an even integer factor, every
  voxel at a label boundary is an exact tie between two labels. On the torch resampling path these ties went to the
  smallest label, usually background, which eroded the foreground. Now they go to the label of the nearest neighbour
  (`seg_tiebreak='nearest'`). This changes preprocessed segmentations, the augmented segmentations during training and
  how the cascade uses the prediction of the previous stage. Predictions of single-stage models are not affected. The
  old behaviour can be restored in the plans, see [segmentation resampling][ct-resampling].
- **Segmentation resampling is several times faster** with many labels, on the default and on the torch path. The
  results are identical, except in the in-plane step of the torch path's separate-z resampling, where a voxel at a
  near tie between two labels can in rare cases get the other label. Image resampling along the anisotropic axis needs less memory, which makes preprocessing
  with many processes much faster.
- **Image resampling is about 4x faster** on large images (order 3, the default for images in preprocessing and for
  test images at inference): a 1059 x 512 x 512 CT resampled to 0.78 mm takes 8.7 s instead of 33 s. It computes the
  same cubic spline one axis at a time, and the results are bit-identical to before.
- **Predicting a single case starts the GPU sooner.** The streaming predictor preprocesses a single case with several
  CPU threads (`num_threads` of `resample_data_or_seg_to_shape`), and `nnUNetv2_hub predict` reads and preprocesses
  the image while the network is built (`preprocess_single_case_in_background`,
  `predict_single_case_streaming(..., preprocessed=...)`). On that CT with `nnUNetv2_hub predict kits2019` the GPU
  waited 1.6 s instead of 12.6 s for the image, and the whole command took 21.5 s instead of 32 s, with an identical
  segmentation.
- **Loading a model for inference skips the random weight initialization** when the trainer builds the default network
  (its `build_network_architecture` is nnUNetTrainer's): the checkpoint replaces those weights anyway. About 0.9 s less
  per model load for a ResEnc L.
- **Training patch placement.** Foreground patches are now always centered on a foreground voxel and can reach past the
  border of the case on both sides. Before, they were kept inside the case at the lower border but not at the upper one.
  See [training patches][ct-patches].
- With `torch.compile`, the whole compound loss is compiled instead of only its Dice part. With many classes this
  needs less GPU memory and time. The cross-entropy's `log_softmax` now runs in float32, which changes results very
  slightly. See [compound loss][ct-loss].
- Training needs less host work per iteration. nnU-Net uses fused SGD on CUDA, keeps the step outputs on the GPU and
  writes `progress.png` at most once a minute. See [training loop][ct-loop].
- The online evaluation during training no longer builds a one-hot. That one-hot needed a lot of GPU memory with many
  classes. See [online evaluation][ct-online-eval].
- `nnUNetv2_train --c` continues from `checkpoint_best` if it has more finished epochs than `checkpoint_latest`.
  Before, a crash could lose up to 49 epochs. Under DDP, rank 0 chooses the checkpoint for all ranks. If a checkpoint
  cannot be read because of a storage error, the training stops with an error.
- `nnUNetPredictor` no longer turns on `torch.backends.cudnn.benchmark`. The first case is faster and needs less GPU
  memory. With the setting on, predictions could also differ slightly between runs. See [cudnn.benchmark][ct-cudnn].
- `nnUNetPredictor` keeps the weights of a single model loaded between cases. See [model weights][ct-weights].
- Inference preprocessing skips the nonzero mask when the normalization does not need it, and cropping to the nonzero
  region is faster. See [nonzero mask][ct-return-seg].
- The tile weighting of the sliding window is built faster, and the final argmax needs less memory.
- The NIfTI readers make fewer copies of the image. Reading a large CT with the nibabel readers raised the peak memory
  by 7.6 GB and now by 2.9 GB. See [NIfTI readers][ct-readers].
- 2D TIFF segmentations are compressed with PackBits. See [TIFF][ct-tiff].
- The evaluation computes its metrics from one confusion matrix per case, which is much faster with many classes.
  Reference and prediction must have the same shape and integer values. Otherwise a `ValueError` is raised.
- `nnUNetv2_determine_postprocessing` keeps the largest-component step of a region only if no other class or region
  gets worse. With nested regions, as in BraTS, removing components of one region could lower the Dice of the others.
- Data loading is faster. nnU-Net turns on blosc2's read-ahead where the installed blosc2 supports it, crops the
  segmentation in a second thread and caps the blosc2 chunks of newly preprocessed data at 1.5 MiB.
- The fingerprint extraction stops at the first case that fails and names its files. Before, the error came only after
  all other cases were analysed and did not say which case failed.
- The `torch.compile` cache is kept in `~/.cache/nnunetv2/torchinductor` (or under `XDG_CACHE_HOME`) unless
  `TORCHINDUCTOR_CACHE_DIR` is set. Later runs start with a warm cache. Importing nnU-Net is also faster.
- With W&B logging under DDP, only global rank 0 creates a W&B run. See [W&B under DDP][ct-wandb].
- `nnUNetv2_train -num_gpus X` passes `SIGUSR1` on to its worker processes. See [SIGUSR1 launcher][ct-sigusr1].
- Custom trainers and other code that builds on nnU-Net should also check these changes:
  - `local_rank` is the GPU on the node and `global_rank` decides who writes files. See [ranks][ct-ranks].
  - Under DDP, `do_split` must be called by all ranks. See [do_split][ct-split].
  - `oversample_foreground_percent` is a property now. See [oversampling][ct-oversample].
  - `checkpoint_best` is written through `_maybe_save_checkpoint_best`. See [checkpoint_best][ct-best].

### Deprecated

- `AllGatherGrad` (`nnunetv2.utilities.ddp_allgather`). Use `AllReduceGrad` from `nnunetv2.utilities.ddp`. See
  [ranks][ct-ranks].
- The module `experiment_planners/resencUNet_planner.py`. It only re-exports `ResEncUNetPlanner` with a warning.
  `-pl ResEncUNetPlanner` now resolves to the same class as the ResEnc presets.

### Removed

- `postprocessing.pkl` is no longer written.
- `DeepSupervisionWrapper` no longer accepts `weight_factors=None`. That option had not worked since 2.3.1.

### Security

- Pickles of older versions (`<case>.pkl`, `postprocessing.pkl`, `.pth` checkpoints) are loaded with a restricted
  unpickler. It only rebuilds plain data, numpy arrays and tensors. To load other files that you trust, set
  `nnUNet_allow_unsafe_pickle=1`.
- Plans files can only name `torch.nn.Module` classes for the network and its arguments. These must come from torch,
  dynamic_network_architectures, nnunetv2, registered nnU-Net plugins, packages listed in `nnUNet_trusted_packages` or
  packages that are already imported.
- Model downloads are staged in a private temporary directory.
- [SECURITY.md](SECURITY.md) explains how to report a vulnerability and what nnU-Net loads safely.

### Fixed

- All data augmentation workers started from the same torch random state. They applied the same sequence of
  augmentations, each to different cases. batchgenerators 0.25.6 reseeds torch in every worker.
- Data augmentation workers could crash with `free(): corrupted unsorted chunks` or similar heap errors on Intel CPUs
  when training on thin 3D patches. batchgeneratorsv2 0.3.8 avoids the oneMKL FFT problem behind this.
- The dataset fingerprint counted voxels with the ignore label as foreground in the intensity statistics. This changes
  the CT normalization of datasets with an ignore label.
- In region-based training with an ignore label, the BCE term of the loss was multiplied by the number of regions
  (GitHub issue #3106). It is now the mean over the voxels that are not ignored, as without an ignore label. This changes
  training of such datasets. To keep the old weighting, set `weight_ce` of `DC_and_BCE_loss` to the number of regions.
- DDP training without deep supervision crashed in the first epoch.
- DDP training hung or aborted with batch Dice when the batch size was not divisible by the number of GPUs. Batch Dice
  is used by every 2d configuration.
- Under DDP, rank 0 could evaluate the validation folder while other ranks were still writing to it.
- Under DDP, the network was compiled a second time at the start of the final validation.
- `splits_final.json` is written atomically, and under DDP only global rank 0 creates it. Trainings that started at the
  same time could read a partially written file before.
- Training on datasets in the old `.npz` format could fail with "mmap length is greater than file size", and data
  loader workers could crash. The data loaders are now created after the data is unpacked.
- `nnUNetv2_train --val --val_best` works for trainings without `checkpoint_final`, for example ones that were stopped
  early.
- Training on CUDA crashed when Triton was not installed. nnU-Net now trains without `torch.compile` and says why.
- Writing preprocessed `.b2nd` files raises on write errors and never leaves partial files. On a full NFS share,
  preprocessing could finish without an error and leave truncated cases.
- `SimpleITKIOWithReorient` wrote label values of 256 and above wrapped around to uint8.
- The SimpleITK readers read multi-component (vector) images with the components as channels. Before, the components
  became a spatial axis and the spacing lost a dimension.
- Segmentations with several channels, such as RGB PNGs, are rejected when the dataset is checked or planned. They used
  to fail only in training. The dataset integrity check also reports mismatched geometry dimensions clearly.
- `nnUNetv2_predict` ignored `-num_parts` and `-part_id` when multiprocessing was off (`-npp 0 -nps 0`), so every part
  predicted all cases (GitHub PR #3108). In Python, `predict_from_files` now also refuses `part_id == num_parts`.
- The inference instructions of `nnUNetv2_find_best_configuration` were missing the command that predicts the previous
  stage of a cascade.
- `nnUNetv2_find_best_configuration` and `nnUNetv2_export_model_to_zip` work with plans identifiers that contain `__`.
- `nnUNetv2_export_model_to_zip --not_strict` had no effect.
- `nnUNetv2_plot_overlay_pngs` failed with 15 or more labels in a slice and could pick a slice that missed small
  classes. It drew constant slices black and took minutes per case with thousands of labels.
- Model downloads work without a `Content-Length` header. The downloaded file is closed when a download fails.
- `distutils` is no longer used, so preprocessing works on Python 3.12 without setuptools.
- `generate_dataset_json` wrote the `release` value into the `citation` field.
- The shape mismatch error of `load_pretrained_weights` prints the expected shape instead of the whole tensor.
- The RibFrac conversion script wrote fracture instance ids as labels. It now writes binary labels and keeps the
  instance ids and fracture types in separate files. It can also fix a dataset that was converted with the old script.

## 2.8.1 (2026-07-01)

### Fixed

- When sliding window prediction failed, the thread that feeds patches to the device could keep the process from
  exiting.

## 2.8.0 (2026-06-05)

### Requirements

- `blosc2>=3.3.2`. Older blosc2 versions did not work with Python 3.11.
- `dynamic-network-architectures>=0.4.4`.
- New optional extra `intel_macos` for Intel Macs. It pins `torch<2.3` and `numpy<2`. See
  [Installation and setup](documentation/getting-started/installation-and-setup.md).

### Added

- **External trainers.** Set `nnUNet_extTrainer` to folders that contain trainer classes. `nnUNetv2_train` and
  `nnUNetv2_predict` then also find trainers outside the nnU-Net package. See
  [Share models with custom trainers](documentation/how-to/share-models-with-custom-trainers.md).
- PrimusV2 and PrimusV3 trainers (`nnUNet_PrimusV2S_Trainer` to `nnUNet_PrimusV3L_Trainer`) and a description of
  Primus with a current recommendation. See [Primus](documentation/primus.md).

### Changed

- A missing `nnUNet_raw`, `nnUNet_preprocessed` or `nnUNet_results` no longer prints a warning when nnU-Net is
  imported. A command that needs the variable raises an error that names it.
- `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` in `nnunetv2.paths` are path-like objects now, which read
  the environment variable when they are used. Code that checks them with `is None` must use `bool(...)` or
  `.is_set()` instead.
- Newly preprocessed data is compressed with LZ4HC, and its blosc2 chunks and blocks no longer span the input
  channels. Data that is not resampled gets better chunk sizes. Existing preprocessed data stays readable.
- Inference raises an error when a segmentation export worker dies, for example when the system ran out of RAM.
  Before, it could wait forever.

### Fixed

- `nnUNetv2_download_pretrained_model_by_url` works with Zenodo again.
- Training could fail with a `PermissionError` when files in the preprocessed folder were created by another user.
- `predict_from_files_sequential` works with cascade models and when no segmentations of a previous stage are given.
- Exporting the segmentations for the next stage of a cascade could fail in blosc2 with "Could not build empty array".
- `nnUNetv2_ensemble --save_npz` wrote the probabilities into the `.pkl` file instead of the case properties.
- `nnUNetv2_ensemble` did not copy the `dataset.json` it was given to the output folder.
- The benchmark trainers print their logs when a training ends early with an error, and a keyboard interrupt is no
  longer reported as running out of memory.

## 2.7.0 (2026-04-09)

### Requirements

- `acvl-utils>=0.2.6` and `batchgeneratorsv2>=0.3.2`.

### Added

- **Logging with Weights & Biases.** Set `nnUNet_wandb_enabled=1` to log trainings to W&B. Custom loggers can be added
  as well. See [Logging](documentation/reference/logging.md).
- `nnUNetv2_predict --not_on_device` aggregates the sliding window predictions on the CPU. This helps with large
  images on GPUs with little memory.
- The planning and preprocessing commands show a progress bar by default. `--no_pbar` hides it, for example in
  cluster logs. `--verbose` is a separate option now.
- The documentation has new entry points for getting started, how-to guides, reference and explanation. See
  [documentation/README.md](documentation/README.md).

### Changed

- The `build_network_architecture` method of trainers takes `(plans_manager, configuration_manager,
  num_input_channels, num_output_channels, enable_deep_supervision)`. Trainers with the signature of 2.3.1 keep working
  and get a deprecation warning.
- Normalization into float16 uses a larger lower bound for the standard deviation, so near-constant images no longer
  overflow.
- The data loader uses memory more efficiently and allocates less often.

### Fixed

- `nnUNetv2_ensemble` applied the nonlinearity a second time to the averaged probabilities. This gave wrong
  segmentations for region-based models.
- Several fixes for the cascade. The data loader pads and shapes the segmentation of the previous stage correctly.
  Predictions for the next stage are written even if the file already exists.
- Predicting from files started a new process for every queue. This could create about 20 extra processes and exhaust
  the memory.
- Training works with torch versions before 2.3 again.
- `nnUNetTrainerDA5` works again.

## 2.6.4 (2026-02-04)

### Requirements

- torch 2.9 is excluded (`torch>=2.1.2,!=2.9.*`). torch 2.10 and newer can be used again.

### Fixed

- The Dice loss and its statistics are computed in float32, for compatibility with torch 2.10.

## 2.6.3 (2026-01-27)

### Requirements

- `torch<2.9.0`. torch 2.9.0 has a severe performance regression with 3D convolutions under mixed precision.

### Added

- `SimpleITKIOWithReorient`, a SimpleITK reader and writer that reorients images to RAS.

### Fixed

- With an ignore label, the sampling locations of the annotated region did not include annotated background voxels.
  This takes effect for newly preprocessed data.
- Running `nnunetv2/run/run_training.py` directly as a script failed with a `TypeError`.

## 2.6.2 (2025-06-02)

### Requirements

- `dynamic-network-architectures>=0.4.1,<0.5` and `batchgeneratorsv2>=0.3.0`.
- `dicom2nifti` is no longer a dependency.

### Added

- Primus trainers (`nnUNet_Primus_S_Trainer`, `_B_`, `_M_` and `_L_`) for the Transformer-based Primus architecture,
  and `nnUNetTrainer_warmup` with a learning rate warmup.
- `nnUNetPlannerResEncL_noResampling` creates plans that keep every case at its own spacing.
- The environment variables `nnUNet_npp` and `nnUNet_nps` set the default number of preprocessing and export processes
  of `nnUNetv2_predict`. With `-npp 0 -nps 0` it predicts without worker processes.
- `PolyLRScheduler.get_last_lr()`.

### Fixed

- Preprocessing could crash with a segmentation fault in blosc2, and its background workers could die.
- blosc2 memory mapping is not used on Windows, where it caused problems.
- Continuing or fine-tuning from a checkpoint without optimizer state failed.
- `predict_from_files` failed when no output file names were given.
- `predict_from_data_iterator` could fail with memory alignment errors on large tensors.

## 2.6.0 (2025-02-25)

### Requirements

- Python 3.10 or newer (was 3.9).
- New dependency `blosc2>=3.0.0b1`.
- `acvl-utils>=0.2.3` and `batchgenerators>=0.25.1`.

### Added

- `generate_dataset_json` has the new arguments `citation` and `converted_by`. Its default license text asks you to
  look the license up.
- Paths in the `dataset` key of `dataset.json` can contain environment variables.
- `nnUNetTrainer_noDummy2DDA`.
- Dataset conversion scripts for BraTS 2024, TotalSegmentator MRI, RibFrac and RibSeg.

### Changed

- **New format for preprocessed data.** Cases are stored as blosc2 files (`.b2nd`) and read directly during training.
  The data is no longer unpacked before training, and `nnUNetv2_train --use_compressed` was removed. Data preprocessed
  by older versions (`.npz`) can still be used.
- Inference is faster. Patches are copied to the GPU in a background thread, the argmax runs in numpy, and the softmax
  is skipped when no probabilities are exported.
- Preprocessing samples the foreground locations faster.
- For custom trainers, one data loader class, `nnUNetDataLoader`, replaces `nnUNetDataLoader2D` and
  `nnUNetDataLoader3D`. The dataset classes are `nnUNetDatasetBlosc2` and `nnUNetDatasetNumpy`. The `unpack_dataset`
  argument of `nnUNetTrainer.__init__` was removed.

### Fixed

- `nnUNetTrainer_probabilisticOversampling` uses the intended oversampling probability.
- `GradScaler` no longer raises deprecation warnings with recent torch versions.

## 2.5.2 (2025-02-04)

### Requirements

- `numpy>=1.24`.

### Added

- `nnUNetPredictor.predict_from_files_sequential` predicts without worker processes.

### Changed

- Checkpoints are loaded with `weights_only=False`, so they still load with torch 2.6, which changed that default.

### Fixed

- `NibabelIOWithReorient` wrote segmentations back in the wrong orientation for some image orientations.
- Training 2d configurations failed on images without annotated pixels.
- `get_network_from_plans` ignored its `deep_supervision` argument.
- After initialization, `nnUNetPredictor` holds the weights of the first fold. Before, the network had random weights
  until the first prediction.

## 2.5.1 (2024-07-29)

### Requirements

- New dependencies `batchgeneratorsv2>=0.2` and `einops`.

### Added

- Planners that resample with torch: `nnUNetPlanner_torchres`, `nnUNetPlannerResEncL_torchres` and
  `nnUNetPlannerResEncL_torchres_sepz`.
- `.gipl` files can be read with `SimpleITKIO`.
- `nnUNetTrainer_500epochs`, `nnUNetTrainer_750epochs` and `nnUNetTrainer_onlyMirror01_DASegOrd0`.
- Dataset conversion scripts for BraTS 2019 and AbdomenAtlas 1.0.

### Changed

- Data augmentation uses batchgeneratorsv2 and needs less RAM. Custom trainers that override
  `get_training_transforms` or `get_validation_transforms` must return batchgeneratorsv2 transforms.
- `torch.compile` is turned off on CPU, Apple MPS and Windows, where it failed.
- The readers compare the geometry of the images of one case with a tolerance instead of exact equality.
- `NibabelIO` warns instead of failing when the affine of an exported segmentation does not match the original.
- Inference reports an error when the trainer class of a model cannot be found.

### Fixed

- Exporting 2d predictions used the spacing of the wrong axis when the plans transpose the axes.
- Training with deep supervision turned off failed in the data loader.
- Region-based training could fail with an `UnboundLocalError`.
- The dataset integrity check could fail with a `FileNotFoundError`.
- `on_train_end` also runs when a training fails with an out of memory error, so the data loader workers are shut down.
- Plans in the old format with a `ResidualEncoderUNet` were converted incorrectly to the new architecture format.

## 2.4.2 (2024-04-25)

### Fixed

- `predict_single_npy_array` and other predictions from numpy arrays failed with "not enough values to unpack".

## 2.4.1 (2024-04-18)

### Changed

- Errors during preprocessing are reported as soon as they happen.

## 2.4 (2024-04-18)

### Requirements

- `torch>=2.1.2` (was 2.0.0) and `dynamic-network-architectures>=0.3.1,<0.4`.
- A build requirement of `setuptools>=67.8.0`. Installation failed with older setuptools.

### Added

- **Residual encoder presets** `nnUNetPlannerResEncM`, `nnUNetPlannerResEncL` and `nnUNetPlannerResEncXL`. They need
  more GPU memory than the default configuration and segment better, especially on large datasets. See
  [Residual Encoder Presets](documentation/resenc_presets.md).
- Documentation of the [ignore label](documentation/ignore_label.md).

### Changed

- `torch.compile` is on by default for training. Set `nnUNet_compile=f` to turn it off.
- `-gpu_memory_target` defaults to the GPU memory target of the chosen planner instead of 8 GB.
- Inference is faster. It uses `torch.inference_mode` and cuDNN benchmarking and allocates less memory for the tile
  weighting and for cropping.
- Unpacking the preprocessed data was reworked to handle broken `.npy` files more robustly.

### Fixed

- Fine-tuning with DDP loaded the pretrained weights of every rank onto the first GPU.
- The resampled shape could be computed incorrectly in `resample_data_or_seg_to_spacing`.
- Normalization scheme names in `dataset.json` were case-sensitive.

## 2.3.1 (2024-02-21)

### Requirements

- `acvl-utils>=0.2,<0.3` and `dynamic-network-architectures>=0.2,<0.4`. The upper bounds protect against breaking
  changes in these packages.

### Changed

- **Network architectures in the plans.** The plans name the network class and its keyword arguments, which makes it
  easier to plan custom architectures. Old plans keep working with a warning.
- For custom trainers, `build_network_architecture` takes `(architecture_class_name, arch_init_kwargs,
  arch_init_kwargs_req_import, num_input_channels, num_output_channels, enable_deep_supervision)`. Overrides with the
  old signature must be updated.
- Deep supervision can be switched off with the trainer attribute `enable_deep_supervision`.
  `nnUNetTrainerNoDeepSupervision` works again.
- A `splits_final.json` in the raw dataset folder is copied to the preprocessed folder during experiment planning.
- `nnUNetv2_predict --disable_progress_bar` hides the progress bar.
- `nnUNetTrainerDA5` works with multiple GPUs.

### Fixed

- The 2d patch size of the default configuration was capped at 512 by mistake.
- A barrier before the validation prevents NCCL timeouts in DDP trainings. Batch size and oversampling are computed
  correctly for DDP trainings.
- Inference with large images could run out of memory. GPU memory is freed when inference falls back to the CPU.
- Unpacking the preprocessed data checks that the `.npy` files can be read and extracts broken ones again.
- Training ended with an `AttributeError` with the single-threaded data augmenter.

## 2.2.1 (2024-02-21)

### Requirements

- `dynamic-network-architectures==0.2`.

### Added

- Documentation and conversion script for the autoPET II challenge.

### Changed

- `SimpleITKIO` writes compressed files.
- Plans can be moved to another dataset also when their configurations inherit from each other. The moved plans get
  the new plans name.

### Fixed

- The tile weighting of the sliding window could overflow in float16.
- `nnUNetv2_install_pretrained_model_from_zip` and `nnUNetv2_export_model_to_zip` did not work.

## 2.2 (2023-09-19)

### Requirements

- `torch>=2.0.0`.
- `medpy` is no longer a dependency.

### Added

- **New inference API.** The `nnUNetPredictor` class predicts from files, from numpy arrays and from custom data
  iterators. See [nnunetv2/inference/readme.md](nnunetv2/inference/readme.md).
- Experimental `torch.compile` support. It is off by default. Set `nnUNet_compile=1` to turn it on.
- `nnUNetv2_train --val_best` runs the validation with `checkpoint_best`.
- `dataset.json` can list the image and label files of each training case under a `dataset` key, instead of using the
  `imagesTr` and `labelsTr` folders.
- Dataset conversion scripts for KiTS2023, ACDC, M&Ms and EMIDEC.

### Changed

- Preprocessing checks that image and segmentation shapes match.
- Preprocessing, fingerprint extraction and inference handle their worker processes more robustly. Inference checks
  for dead workers.

### Fixed

- The default of `-np` in `nnUNetv2_plan_and_preprocess` and `nnUNetv2_preprocess` follows the configurations
  selected with `-c`. Before, `-c 3d_fullres` alone failed because the default `-np` had three values.
- The final checkpoint stored the wrong epoch.
- `NibabelIO` computed spacings incorrectly in some cases.
- Experiment planning could fail with an `IndexError` on some 3D datasets.
- The evaluation of region-based models failed to parse region labels.
- The final validation of DDP trainings put all ranks on the first GPU.

## 2.1 (2023-03-27)

### Requirements

- Python 3.9 or newer.

### Added

- `nnUNetTrainer_250epochs`, `_2000epochs`, `_4000epochs` and `_8000epochs`, and versions of them without mirroring
  (`nnUNetTrainer_250epochs_NoMirroring` and so on).

### Changed

- `nnUNetv2_train` refuses to combine `--c` with `-pretrained_weights`.

### Fixed

- `nnUNetv2_predict` averaged fold ensembles incorrectly. It divided by the number of folds after every fold.
- `SimpleITKIO` returned a malformed spacing for 2d images.

## 2.0 (2023-03-17)

First release of nnU-Net v2. It segments as well as nnU-Net v1 but was reworked from the ground up to be easier to use
and to extend. See [What is different in v2?][v2-diff] and the
[migration guide from v1](documentation/tldr_migration_guide_from_v1.md).

### Added

- Plans are JSON files. Configurations have names, can inherit from each other and can be chained into custom
  cascades.
- Images can be read in many formats besides NIfTI, and your own readers and writers can be added.
- Hierarchical labels (regions), such as the tumor regions of BraTS, are supported natively.
- One trainer class, `nnUNetTrainer`, covers multi-GPU training, the cascade and region-based training.
- nnU-Net runs on Linux, Windows and macOS, on CUDA GPUs, CPUs and Apple MPS devices.
- nnU-Net v1 and v2 can be installed side by side. Datasets (not trained models) can be converted from v1 with
  `nnUNetv2_convert_old_nnUNet_dataset`.

[ct-resenc-data]: documentation/changes-for-custom-trainers.md#resenc-planners-own-data-folder-with-a-custom-target-spacing-or-preprocessor
[ct-ds-weights]: documentation/changes-for-custom-trainers.md#nnunettrainer_get_deep_supervision_weights-the-deep-supervision-weights-for-a-custom-_build_loss
[ct-pretrained]: documentation/changes-for-custom-trainers.md#pretrained-trainers-use-nnunettrainerinitialize-new-hook-_on_network_built
[ct-reorient]: documentation/changes-for-custom-trainers.md#the-default-reader-reorients-to-ras-simpleitkiowithreorient
[ct-sigusr1]: documentation/changes-for-custom-trainers.md#-num_gpus-x-the-launcher-passes-sigusr1-on-to-its-workers
[ct-wandb]: documentation/changes-for-custom-trainers.md#ddp-wb-runs-on-global-rank-0-only
[ct-pickles]: documentation/changes-for-custom-trainers.md#no-pickles-case-properties-are-json-files-older-pickles-are-loaded-restricted
[ct-2d-data]: documentation/changes-for-custom-trainers.md#planning-2d-data-gets-2d-plans-only
[ct-patches]: documentation/changes-for-custom-trainers.md#foreground-training-patches-are-always-centered-on-a-foreground-voxel
[ct-pgps]: documentation/changes-for-custom-trainers.md#progressive-growing-of-patch-size-pgpsefficiencymixin-and-trainers-that-use-it
[ct-sv]: documentation/changes-for-custom-trainers.md#streaming-final-validation-streamingvalidationmixin-and-trainers-that-use-it
[ct-readers]: documentation/changes-for-custom-trainers.md#nifti-readers-images-already-in-memory-and-fewer-copies-of-the-image
[ct-cudnn]: documentation/changes-for-custom-trainers.md#nnunetpredictor-no-longer-turns-on-torchbackendscudnnbenchmark
[ct-weights]: documentation/changes-for-custom-trainers.md#nnunetpredictor-keeps-a-single-models-weights-loaded
[ct-return-seg]: documentation/changes-for-custom-trainers.md#inference-preprocessing-can-skip-the-nonzero-mask-return_segfalse
[ct-loop]: documentation/changes-for-custom-trainers.md#training-loop-fused-sgd-step-outputs-stay-on-the-gpu-progresspng-at-most-once-a-minute
[ct-best]: documentation/changes-for-custom-trainers.md#checkpoint_best-is-written-through-_maybe_save_checkpoint_best
[ct-oversample]: documentation/changes-for-custom-trainers.md#ddp-oversample_foreground_percent-is-the-value-for-the-whole-batch-again-after-_set_batch_size_and_oversample
[ct-checkpoints]: documentation/changes-for-custom-trainers.md#checkpoints-are-safetensors-files-now-pth-checkpoints-are-still-read
[ct-loss]: documentation/changes-for-custom-trainers.md#the-compound-loss-is-compiled-as-a-whole-and-_build_loss-picks-its-loss-classes-from-class-attributes
[ct-online-eval]: documentation/changes-for-custom-trainers.md#the-online-evaluation-no-longer-builds-a-one-hot
[ct-resampling]: documentation/changes-for-custom-trainers.md#segmentation-resampling-ties-are-broken-differently-and-the-memory-efficient-branch-is-now-the-default
[ct-split]: documentation/changes-for-custom-trainers.md#ddp-do_split-must-be-called-by-all-ranks
[ct-tiff]: documentation/changes-for-custom-trainers.md#2d-tiff-predictions-use-packbits-tiff-may-select-naturalimage2dio
[ct-ranks]: documentation/changes-for-custom-trainers.md#multi-node-ddp-local_rank-is-no-longer-the-rank-you-want-for-file-writes
[v2-diff]: documentation/changes-for-custom-trainers.md#what-is-different-in-v2
[graceful-stop]: documentation/multi_gpu_training.md#stopping-gracefully-when-a-cluster-job-runs-out-of-time
