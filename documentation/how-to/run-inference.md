# Run Inference

This guide covers prediction, optional ensembling, and postprocessing.

## Before you start

Input images must match the trained dataset's naming convention and file endings. See:

- [Dataset and input format reference](../reference/dataset-format.md)

If you previously ran `nnUNetv2_find_best_configuration`, use the commands it generated in `inference_instructions.txt` whenever possible.

## Predict with a trained configuration

```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_NAME_OR_ID -c CONFIGURATION
```

If you want to ensemble probability outputs from multiple configurations, add `--save_probabilities`:

```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_NAME_OR_ID -c CONFIGURATION --save_probabilities
```

By default, inference uses the 5 trained folds as an ensemble. If you trained the `all` fold and want to use only that model:

```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_NAME_OR_ID -c CONFIGURATION -f all
```

### Memory-efficient (streaming) inference (optional)

For datasets with many classes and/or very large images, where the default predictor needs too much RAM/VRAM,
`nnUNetv2_predict_streaming` is an optional drop-in alternative that streams the prediction so the full probability
volume is never held in memory. With `--save_probabilities` it writes the probabilities to disk as it goes (`.b2nd`
files instead of `.npz`; `nnUNetv2_ensemble` does not read them). Its resampling follows the
plans, so the segmentations match those of `nnUNetv2_predict` up to floating-point rounding at label boundaries.
See:

- [Memory-efficient (streaming) inference](run-inference-streaming.md)

## Ensemble multiple configuration outputs

```bash
nnUNetv2_ensemble -i FOLDER1 FOLDER2 -o OUTPUT_FOLDER -np NUM_PROCESSES
```

The input folders must contain probability files produced with `--save_probabilities`.

## Apply postprocessing

```bash
nnUNetv2_apply_postprocessing \
  -i FOLDER_WITH_PREDICTIONS \
  -o OUTPUT_FOLDER \
  -pp_file POSTPROCESSING_FILE \
  -plans_json PLANS_FILE \
  -dataset_json DATASET_JSON_FILE
```

For single-configuration predictions, `plans.json` and `dataset.json` are usually copied automatically. For ensemble outputs, provide them explicitly.

## Predict from a model folder

If you want to run inference directly from an exported or copied model folder:

```bash
nnUNetv2_predict_from_modelfolder -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER
```

## Checkpoints: `.safetensors` and `.pth`

nnU-Net writes its checkpoints as safetensors files (`checkpoint_final.safetensors`, ...). Models trained with older
versions have `.pth` files, which are still read. `-chk` takes either name: if the file does not exist, the same name
with the other extension is used, so the default `-chk checkpoint_final.safetensors` also finds a
`checkpoint_final.pth`.

A `.pth` is a pickle, and loading a pickle can run any code it contains. nnU-Net therefore loads `.pth` files with
a restricted unpickler, which only rebuilds tensors and plain data; a file that asks for anything else is
refused (see [SECURITY.md](../../SECURITY.md)). A safetensors file holds only data. To convert the
`.pth` checkpoints of finished trainings:

```bash
nnUNetv2_convert_checkpoints_to_safetensors -i $nnUNet_results/DatasetXXX_Name
```

It searches the folder recursively, verifies every new file against its `.pth` and then deletes the `.pth`
(`--keep_pth` keeps it). After that, only nnU-Net versions that read safetensors checkpoints can use the model.

Opening a safetensors checkpoint cannot run code, but loading a model folder still imports the classes its
`plans.json` and the checkpoint's trainer name refer to. So only use model folders from sources you trust either way.

## Export and import your own trained model

To move a trained model to another machine:

1. Export it:

```bash
nnUNetv2_export_model_to_zip -d DATASET_NAME_OR_ID -o MODEL.zip
```

2. Install it on the target machine:

```bash
nnUNetv2_install_pretrained_model_from_zip MODEL.zip
```

The target machine still needs a compatible nnU-Net installation and all dependencies. The zip contains the
checkpoints in the format they have on disk; an nnU-Net version that predates safetensors checkpoints cannot use a zip
with `.safetensors` files.

If the model was trained with a custom `nnUNetTrainer` subclass, the target machine also
needs that trainer class to be importable. See:

- [Share models trained with a custom trainer](share-models-with-custom-trainers.md)

## Public pretrained models

The old page on pretrained-model inference remains here:

- [How to run inference with pretrained models](../run_inference_with_pretrained_models.md)

Check that page for the current status before relying on it.
