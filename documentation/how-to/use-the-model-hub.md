# Use Pretrained Models From the nnU-Net Model Hub

The nnU-Net model hub hosts nnU-Net models trained on public datasets. The models live on
[Hugging Face](https://huggingface.co/MIC-DKFZ); `nnUNetv2_hub` finds, downloads and runs them. Every model was
trained on one dataset and evaluated with nnU-Net's 5-fold cross-validation. Its model card lists the input channels,
the labels, the cross-validation results per label, the licenses and what to cite.

Inference runs on your machine. Images are never uploaded anywhere.

To publish your own models, see [Publish models on the model hub](publish-models-on-the-model-hub.md).

## Before you start

- `nnUNetv2_hub` comes with nnU-Net (`nnUNetv2_hub --help`). The hub does not need `nnUNet_raw`,
  `nnUNet_preprocessed` or `nnUNet_results`.
- The first use of a model downloads it, so that needs internet access. Models are cached in
  `~/.cache/nnunet_hub` (set `nnUNet_hub_cache` to use another folder). `nnUNetv2_hub cache dir` prints the folder,
  `nnUNetv2_hub cache rm` deletes it.
- A GPU is strongly recommended. Without one, the hub runs on Apple MPS or the CPU, which is much slower.
- On Windows, [enable long paths](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation):
  some models have files whose paths in the cache are longer than 260 characters.

## Find a model

```bash
nnUNetv2_hub search                           # every model
nnUNetv2_hub search --modality MRI prostate   # imaging modality and words
nnUNetv2_hub search --label kidney --modality CT
nnUNetv2_hub search --channel FLAIR           # models that take a FLAIR input
nnUNetv2_hub search --commercial              # only weights licenses that allow commercial use
nnUNetv2_hub info kits2019                      # everything about one model
```

- Free text: every word must occur, as the start of a word, in the dataset name, its description, a label or an
  input channel name.
- `--modality CT|MRI|PET|other` is derived from the input channels. MRI models usually name their sequences
  (`T1`, `T2`, `FLAIR`, `ADC`) rather than "MRI", so use `--modality` to filter by modality and `--channel` to check
  for a specific input.
- `--label` matches part of a label name, `--license` part of the weights license.

`search` lists one model per row, best matches first. Each row starts with the dataset's short name (`kits2019`,
`msd-liver`, `brats2024-goat`), which is what you type in all other commands. Short names are the names people know
the datasets by, with the full year for datasets that have yearly editions and the task for challenges with several.
A model that is not the best of its dataset is listed by its repo id instead, with its rank. The row goes on with the
modality and input channels, the weights license, and the labels that match your query with their own
cross-validation Dice. Cross-validation Dice compares models of the same dataset only: datasets differ in images,
annotation protocols and label definitions. `--json` adds the tier, all labels and the matched labels' output values.

`info` shows the description of the training data, the input channels in the order the model expects them, the file
ending, the integer value of each label in the output with that label's cross-validation Dice, the variants, the
licenses and the full list of citations.

Commands that take a model accept a dataset's short name, which runs the best model of that dataset, or a model repo
id (`user/model`). Official models also answer to the nnU-Net dataset name and number they were trained as
(`Dataset004_Hippocampus`, `4`), which `info` shows.

## Run a model

```bash
nnUNetv2_hub predict kits2019 -i image.nii.gz -o seg.nii.gz
nnUNetv2_hub predict brats2024-goat -i t1.nii.gz t1ce.nii.gz t2.nii.gz flair.nii.gz -o seg.nii.gz
nnUNetv2_hub predict kits2019 -i input_folder -o output_folder
```

- Several files after `-i`: for a single-channel model these are several cases (give `-o` a folder); for a
  multi-channel model they are the channels of one case, in the order `info` lists them.
- A folder after `-i` uses nnU-Net's file naming (`CASE_0000.nii.gz`, `CASE_0001.nii.gz`, ... for the channels of
  one case). See the [dataset format for inference](../dataset_format_inference.md).
- Input files must have the model's file ending (see `info`). Convert DICOM first, for example with dcm2niix.
- The output is a label map on the grid of the input image. The values are listed by `info`.
- Next to the output, `predict` writes what was run: `-o seg.nii.gz` writes `seg_provenance.json`, `-o folder` writes
  `folder/hub_provenance.json`. It names the model, its revision, the settings, the licenses and what to cite.
- Pass all cases in one call. Loading the model (and compiling it on a GPU) takes several seconds per call.

From Python:

```python
from nnunetv2.hub import load

with load('kits2019') as model:
    seg = model.predict('image.nii.gz')                 # numpy array with the label values from `info`
    model.predict('image.nii.gz', output='seg.nii.gz')  # or write a file
    model.predict_batch(['a.nii.gz', 'b.nii.gz'], ['a_seg.nii.gz', 'b_seg.nii.gz'])
    print(model.describe())                             # model, licenses, what to cite
```

### Speed and accuracy

By default a model runs one network, the one trained on all training cases (`fold all`) where it exists, without
test-time mirroring. Test-time mirroring (`--tta`) improves the results slightly at up to eight times the compute.
For the best results, run the ensemble of the five cross-validation networks with test-time mirroring:
`--tta -f 0 1 2 3 4`.

| option (CLI / `load(...)`) | effect |
|---|---|
| `--tta` / `tta=True` | test-time mirroring: each patch is also predicted mirrored along the axes the model was trained with, up to eight forward passes per patch instead of one. Slightly more accurate, up to eight times slower. Models trained without mirroring ignore it |
| `-step_size 0.7` / `step_size=0.7` | less overlap between sliding-window patches (default 0.5): fewer patches, faster, slightly less accurate at patch borders |
| `-f 0 1 2 3 4` / `folds=(0, 1, 2, 3, 4)` | the ensemble of the five cross-validation networks instead of the network trained on all cases (the default where it exists): five times slower. Together with `--tta` the most accurate setting |
| `--variant nnUNetPlans` / `variant='nnUNetPlans'` | another trained variant of the model, selected by any unique part of its name. `info` lists them |
| `-device cpu` / `device='cpu'` (or `cuda`, `mps`) | the device. Default: a CUDA GPU if there is one, else Apple MPS, else the CPU |

A model runs its network trained on all training cases (`fold all`) if there is one, otherwise the five
cross-validation networks as an ensemble. `info` says which. The cross-validation Dice always comes from the five
cross-validation networks with test-time mirroring, on cases they did not see during training.

By default the hub runs nnU-Net's [streaming predictor](run-inference-streaming.md), which needs much less memory for
many classes and large images. `--classic` uses `nnUNetPredictor` instead. With `--tta` and one fold (`-f 0`), it
reproduces that fold's uploaded cross-validation predictions bit for bit.

## Offline use and pinned versions

```bash
nnUNetv2_hub download kits2019                  # into the cache, ahead of time
nnUNetv2_hub download kits2019 --to my_folder   # into a plain folder
```

`download` prints the model folder. That folder also works with `nnUNetv2_predict_from_modelfolder`.

The registry pins every model to a commit of its repo, so a model only changes when a new revision is registered.
`--revision` runs another commit of a model repo, with the variants and default folds of that commit.

## Licenses and citations

The weights license of each model follows the license of its training data: models trained on data with a
non-commercial (NC) license may only be used non-commercially, and share-alike (SA) terms carry over. Some datasets
add obligations (for example informing the data provider of published results) or require an acknowledgement
sentence. `info`, the model card and every `predict` call list them, together with the full list of papers to cite:
nnU-Net, papers required by how the model was trained, and the training dataset.

## Official and community models

Official models are trained and published by the nnU-Net team under
[MIC-DKFZ](https://huggingface.co/MIC-DKFZ). Community models are hosted by their authors in their own repos and
added to the registry after review. Downloading a model never runs code: weights are loaded only from safetensors,
the classes `plans.json` names for the network are checked before anything is imported, and inference uses nnU-Net's
own trainers. A model that needs a trainer that is not part of nnU-Net is marked `[needs external trainer]`; `info` and
its model card explain how to set it up, and `predict` stops with these steps (and names the best model of the
dataset that runs without it) until you have. The hub never installs that code for you.
See [Share models trained with a custom trainer](share-models-with-custom-trainers.md).

Models trained on non-public data are marked `[non-public data]`. Their cross-validation ran on data that nobody else
has, so their CV Dice cannot be checked or reproduced, and no other model is ranked against them.

## Publish your own models

If you trained nnU-Net models, on a public dataset or on your own non-public data, you can add them to the hub. They
stay in your own Hugging Face account. The nnU-Net team reviews the registration, and then the models show up in `search` like all others. Three
commands package, upload and register them. The requirements and the steps are in
[Publish models on the model hub](publish-models-on-the-model-hub.md).

## Look at the result

```bash
nnUNetv2_hub view image.nii.gz seg.nii.gz                  # axial, coronal and sagittal slice through the labels
nnUNetv2_hub view image.nii.gz seg.nii.gz --at 120 260 85  # through another point (voxel indices i, j, k)
nnUNetv2_hub view image.nii.gz seg.nii.gz --label 2 --crop --style contour
nnUNetv2_hub view image.nii.gz seg.nii.gz --3d             # the labels as 3D surfaces
```

`view` writes one PNG and prints each label's volume, number of connected components (voxels touching at a face,
edge or corner belong together), centroid and bounding box.
Axis ticks are voxel indices of the image file, the same indices `--at` takes. With `--3d` the PNG shows the labels as
lightly smoothed surfaces (no piece is removed or merged), see-through so that labels inside others show, together
with the same three slices, from four directions. `--3d --label N` draws label N solid and the others faint;
`--opacity 1` makes all labels solid. Label names come from the model that wrote the segmentation; pass `--model` for
segmentations that were not written by `predict`.

## Use the hub from AI agents

The hub ships an agent skill (a `SKILL.md` in the Agent Skills format) that teaches AI coding agents to find a
fitting model, run it, check the result and report licenses and citations:

```bash
nnUNetv2_hub skill --install                  # asks which agents to install it for
nnUNetv2_hub skill --install claude codex     # or name them: claude, codex, gemini, copilot, cursor, opencode, agents
nnUNetv2_hub skill --install all
nnUNetv2_hub skill                            # print it
```

`--dir FOLDER` installs it into the skills folder of any other agent.
