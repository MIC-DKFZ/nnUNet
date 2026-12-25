# Train Models

This guide covers training nnU-Net configurations on a prepared dataset.

## Training overview

nnU-Net can create several configurations depending on the dataset:

- `2d`
- `3d_fullres`
- `3d_lowres`
- `3d_cascade_fullres`

Not every dataset gets every configuration. Small datasets may not create the cascade.

Training is usually done as a 5-fold cross-validation so nnU-Net can compare configurations and optionally ensemble them later.

## Basic training command

```bash
nnUNetv2_train DATASET_NAME_OR_ID CONFIGURATION FOLD
```

Examples:

```bash
nnUNetv2_train DATASET_NAME_OR_ID 2d 0
nnUNetv2_train DATASET_NAME_OR_ID 3d_fullres 0
nnUNetv2_train DATASET_NAME_OR_ID 3d_lowres 0
nnUNetv2_train DATASET_NAME_OR_ID 3d_cascade_fullres 0
```

For the cascade, `3d_lowres` must be trained before `3d_cascade_fullres`.

## Important flag for later model selection

If you plan to use `nnUNetv2_find_best_configuration`, train with `--npz`:

```bash
nnUNetv2_train DATASET_NAME_OR_ID CONFIGURATION FOLD --npz
```

This stores validation probabilities needed for automatic configuration comparison and ensembling.

If you already trained without `--npz`, you can rerun validation:

```bash
nnUNetv2_train DATASET_NAME_OR_ID CONFIGURATION FOLD --val --npz
```

## Left and right structures

By default, nnU-Net mirrors images along all axes, during training and for test-time augmentation. Mirrored from left to
right, the left kidney appears on the right side of the image but keeps the label of the left kidney. Usually this is no
problem, because the network can tell the sides apart by the surrounding anatomy. Where such cues are missing, for
example in images of the jaw or of the head and neck, structures such as teeth or parotid glands can get the label of
the other side.

If your model mixes up left and right, or your images show few such cues, train without left/right mirroring:

```bash
nnUNetv2_train DATASET_NAME_OR_ID 3d_fullres 0 -tr nnUNetTrainer_onlyMirror01
```

`nnUNetTrainer_onlyMirror01` mirrors 3D patches along axes 0 and 1 only. Which axis is left/right depends on
`transpose_forward` in the plans file (for example `nnUNet_preprocessed/DatasetXXX_Name/nnUNetPlans.json`):

| `transpose_forward` | left/right axis | trainer |
|---|---|---|
| `[0, 1, 2]` or `[1, 0, 2]` | 2 | `nnUNetTrainer_onlyMirror01` |
| `[2, 0, 1]` | 0 | `nnUNetTrainerNoMirroring` |

- `[2, 0, 1]` means that the voxel spacing is largest from left to right, for example in brain MRI with sagittal slices.
  `nnUNetTrainer_onlyMirror01` would still mirror left and right there, so use `nnUNetTrainerNoMirroring`, which does
  not mirror at all.
- The table is for images that are reoriented to RAS (`SimpleITKIOWithReorient` in the plans file). This is the default
  for new NIfTI, NRRD and MHA datasets since nnU-Net 2.9.0 (see
  [Supported file formats](../dataset_format.md#supported-file-formats)). It relies on the orientation in the image
  headers, so that has to be correct. With other readers, the left/right axis depends on how your images are stored. If
  you are not sure, use `nnUNetTrainerNoMirroring`.
- Where the table allows it, prefer `nnUNetTrainer_onlyMirror01`. On ToothFairy2, disabling only left/right mirroring
  worked better than disabling mirroring entirely (see
  [Scaling nnU-Net for CBCT Segmentation](https://arxiv.org/abs/2411.17213)).
- Inference uses the mirror axes of the training, so you do not need `--disable_tta`. That flag also does not repair a
  model that was trained with left/right mirroring.
- Use the same trainer for all configurations and pass it to `nnUNetv2_find_best_configuration` and `nnUNetv2_predict`
  with `-tr`.

## Device selection

Use `-device` to choose `cpu`, `cuda`, or `mps`.

For multi-GPU systems, select the GPU with `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=0 nnUNetv2_train DATASET_NAME_OR_ID 3d_fullres 0 --npz
```

## torch.compile

On CUDA GPUs, `nnUNetv2_train` uses `torch.compile` by default, which makes training faster depending on the GPU.
`torch.compile` needs Triton, which the Linux CUDA builds of pytorch install. If Triton is not installed, or the GPU's
compute capability is below 7.0 (for example P100 or GTX 10xx), nnU-Net trains without compile and logs a warning that
says why. If you see that warning on a GPU that supports Triton, reinstall the most recent pytorch (see
[Installation and setup](../getting-started/installation-and-setup.md)).

Set `nnUNet_compile=f` (also `false`, `0`) to train without compile, for example if compiling fails on your system:

```bash
nnUNet_compile=f nnUNetv2_train DATASET_NAME_OR_ID 3d_fullres 0
```

The training loop never compiles on CPU, MPS or native Windows, so you don't need to set it there.

## Recommended multi-GPU usage

If you have multiple GPUs, the preferred strategy is usually one training per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 nnUNetv2_train DATASET_NAME_OR_ID 2d 0 --npz
CUDA_VISIBLE_DEVICES=1 nnUNetv2_train DATASET_NAME_OR_ID 2d 1 --npz
```

Distributed training (DDP) is also available. For a single node, use `-num_gpus`:

```bash
nnUNetv2_train DATASET_NAME_OR_ID 2d 0 --npz -num_gpus X
```

For multi-node training, or to use PyTorch's standard launcher, run via `torchrun` (do not pass `-num_gpus` in that case). See [Multi-GPU training](../multi_gpu_training.md) for the full guide covering both options.

## Faster training: progressive growing of patch size (PGPS)

The PGPS trainers train with the progressive patch size schedule of [Progressive Growing of Patch Size: Curriculum
Learning for Accelerated and Improved Medical Image Segmentation](https://arxiv.org/abs/2510.23241) (PGPS-Efficiency).
Training starts with the smallest patch the network accepts (one unit of the encoder's total stride per axis), grows one
axis by one unit at a time and gives every patch size the same number of epochs, so the last part of the training uses the
configured patch size. Batch size, iterations per epoch, the learning rate schedule and inference are unchanged.

```bash
nnUNetv2_train DATASET_NAME_OR_ID 3d_fullres 0 -tr nnUNetTrainer_PGPS
```

| trainer | epochs | compute |
|---|---|---|
| `nnUNetTrainer_PGPS` | 1000 | about 0.4x that of `nnUNetTrainer` (1000 epochs) |
| `nnUNetTrainer_PGPS_2700epochs` | 2700 | about that of `nnUNetTrainer` |
| `nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_2700epochs_SV` | 2700 | about that of `nnUNetTrainer_DASegOrd0_NoMirroring_SV` (1000 epochs) |
| `nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_5400epochs_SV` | 5400 | about that of `nnUNetTrainer_DASegOrd0_NoMirroring_2000epochs_SV` |

The last two are for datasets with many classes (see `nnUNetTrainer_DASegOrd0_NoMirroring_SV` in
[Memory-efficient (streaming) inference](run-inference-streaming.md#streaming-final-validation-in-training)).

- `checkpoint_best` is only written in the last stage, because earlier stages validate on smaller patches.
- With `torch.compile` on a CUDA device, the stages with small patches train with CUDA graphs. Their epochs are 2-3x
  faster that way, with the same numerics.
- To give your own trainer PGPS, mix `PGPSEfficiencyMixin`
  (`nnunetv2/training/nnUNetTrainer/variants/patch_size/nnUNetTrainer_PGPS.py`) in first:
  `class MyTrainer_PGPS(PGPSEfficiencyMixin, MyTrainer)`.
- If you use PGPS, please cite the paper linked above.

## Output location

Training outputs are written under:

```text
nnUNet_results/DatasetXXX_Name/TRAINER__PLANS__CONFIGURATION/fold_X
```

Important artifacts include:

- `checkpoint_final.safetensors`
- `checkpoint_best.safetensors`
- `progress.png`
- `validation/summary.json`
- `validation/*.npz` if `--npz` was enabled

Models trained with older nnU-Net versions have `.pth` checkpoints instead; they are still read everywhere.

## Next steps

- [Find the best configuration](find-best-configuration.md)
- [Run inference](run-inference.md)

## Detailed legacy page

For the original combined workflow document, see [How to run nnU-Net on a new dataset](../how_to_use_nnunet.md).
