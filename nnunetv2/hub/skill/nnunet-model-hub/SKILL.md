---
name: nnunet-model-hub
description: Segment medical images (CT, MRI and other 3D or 2D modalities) with pretrained nnU-Net models from the nnU-Net model hub. Use when the user wants organs, tumors, lesions, vessels, bones or other structures segmented in medical images (NIfTI .nii.gz, .mha, .nrrd and similar), or volumes measured from such segmentations, asks for a pretrained or ready-made segmentation model, or mentions nnU-Net or nnUNetv2_hub. Finds a model that fits the images and the structures, runs it locally, and reports label values, license and citation.
---

# nnU-Net model hub

Pretrained nnU-Net models on Hugging Face. Each was trained on one public dataset and evaluated with a 5-fold
cross-validation. Everything goes through the `nnUNetv2_hub` command, which comes with nnU-Net (check with
`nnUNetv2_hub --help`). Models run locally, and `nnUNetv2_hub` never uploads images. A PNG from `view` that you open is
sent to your model provider, unless you run on a local model.

## 1. Find a model

```bash
nnUNetv2_hub search                          # every model (the hub is small enough to read the whole list)
nnUNetv2_hub search --modality MRI prostate  # imaging modality + words
nnUNetv2_hub search --label kidney --modality CT
nnUNetv2_hub search --commercial             # only weights licenses that allow commercial use
nnUNetv2_hub info kits2019                     # everything about one model
```

How to search:
- Free text: every word must occur, as the start of a word, in the dataset name, description, label or channel names.
  Use what the user said about anatomy, structure, disease and imaging (`liver tumor`, `brain metastases`,
  `pediatric`, `angiography`). Labels are named in words (`left kidney`, `enhancing tumor`); try synonyms and broader
  terms (`kidney` rather than `renal`, `tumor` rather than `carcinoma`) if nothing comes up.
- `--modality CT|MRI|PET|other`: derived from the input channels. Use this rather than `--channel` to filter by
  modality: MRI models usually name their sequences (`T1`, `T1ce`, `T2`, `FLAIR`, `ADC`, `DWI`) instead of "MRI".
- `--channel`: one input channel exactly as models name it, e.g. `--channel FLAIR` or `--channel ADC`. Useful to
  check that the sequences the user has are what a model needs.
- `--label`: substring of a label name.

`search` prints one row per model, best matches first: the name you use in all other commands (the short name, e.g.
`kits2019`; a repo id for a model that is not the best of its dataset), the modality and input channels, the weights
license, and the labels that match the query with their own cross-validation (CV) Dice (other labels are only
counted). A rank column appears when a dataset has several models. `--json` has all labels, the tier, and
`matched_labels` with each matched label's output value and CV Dice, so you need no `info` call to compare them.
`info` shows the description of the training data, the input channels in the order the model expects them, the file
ending, the integer value each label gets in the output with that label's CV Dice, the licenses, and what to cite.

A model fits only if all of this holds:
- the imaging matches its input channels: CT for CT models; for MRI the sequences (T1, T2, FLAIR, ADC, ...). A
  multi-channel model needs every channel, co-registered, in the listed order.
- the structures the user wants are among its labels.
- the images are similar to its training data (body region, population such as pediatric, contrast phase): read the
  description in `info`, and look at the user's image (size, spacing, intensity range).

If several models fit:
- Choose by how close the training data are to the user's images (modality and MRI sequences, body region,
  population, contrast phase) and by the label definition: what exactly a label covers differs between datasets
  (`kidney` and `kidney tumor` as separate labels, `left kidney` and `right kidney`, or `kidney and masses`).
  `info` describes the data and the labels.
- Never compare CV Dice across datasets. The images, annotation protocols and label definitions differ, so the
  numbers are not comparable. Use CV Dice only to choose between models or variants of the same dataset.
- Then prefer a license the user can work with.
- Run several models only when it is not clear which one is best for the task, and then at most 2-3 candidates.
- When the user wants many images segmented, try the candidates on a few cases first, compare the results with
  `view`, then use one model for the rest. If it stays unclear, ask the user.

If no model fits, say so. Do not substitute a model trained on another modality or body region. If you have other
segmentation tools available, they may cover what the hub does not.

## 2. Go ahead or ask first

- Official models (tier `official`, repos of MIC-DKFZ): download and run them without asking when the user asked for
  a segmentation. Downloading runs no code: the weights are safetensors and inference uses nnU-Net's own trainers.
- Ask the user first for a community model (tier `community`), for a model marked `[needs external trainer]` (never
  install extra code yourself), and when the closest model is only an approximate fit.

## 3. Run it

```bash
nnUNetv2_hub predict kits2019 -i image.nii.gz -o seg.nii.gz
nnUNetv2_hub predict brats2024-goat -i t1.nii.gz t1ce.nii.gz t2.nii.gz flair.nii.gz -o seg.nii.gz   # channel order as in info
nnUNetv2_hub predict kits2019 -i input_folder -o output_folder
```

- `-i` with several files: for a single-channel model these are several cases (give `-o` a folder); for a
  multi-channel model they are the channels of one case, in the order `info` lists. Several multi-channel cases: a
  folder with nnU-Net file names (`CASE_0000.nii.gz`, `CASE_0001.nii.gz`, ...).
- Pass all cases in one call (or `load(...)` once and `predict_batch`): loading the model, and compiling it on a GPU,
  takes several seconds per call, and the first case is slower than the rest. The progress lines show the time per case.
- Write the output where the user wants it; otherwise next to the input under another name (`-o ct_seg.nii.gz`, or a
  new folder for several cases), or into the working directory if that is not writable. Tell the user where it is.
- Output names: `-o seg.nii.gz` writes that file and `seg_provenance.json`; `-o folder` writes one file per case,
  named after the case without the `_0000` channel suffix, and `folder/hub_provenance.json`. The provenance file has
  the model, revision, settings, licenses and citations.
- Input files need the model's file ending (see `info`). Convert DICOM first, e.g. with dcm2niix or SimpleITK.
- The first run downloads the model into a cache (`nnUNetv2_hub cache dir`). `nnUNetv2_hub download kits2019` fetches it
  ahead of time, e.g. for machines without internet.

### Options: speed and accuracy

The defaults are fast: one network (`fold all` where it exists) without test-time mirroring. When the user wants the
best possible result and has the compute, add `--tta -f 0 1 2 3 4` (test-time mirroring with the 5-fold ensemble, up
to 40x the compute). When the user asks for more speed, has many cases or no GPU, use the speed options below. Tell
the user what you changed.

| option (CLI / Python `load(...)`) | effect |
|---|---|
| `--tta` / `tta=True` | test-time mirroring: up to 8 forward passes per patch instead of 1. Slightly more accurate, up to 8x slower; models trained without mirroring ignore it |
| `-step_size 0.7` or `0.8` / `step_size=0.8` | less overlap between the sliding-window patches (default 0.5): fewer patches, faster, slightly less accurate at patch borders |
| `-f 0 1 2 3 4` / `folds=(0, 1, 2, 3, 4)` | ensemble of the 5 cross-validation networks instead of the one trained on all cases (`fold all`, the default where it exists): 5x slower, can be a little more robust. With `--tta` the most accurate setting |
| `--variant nnUNetPlans` / `variant='nnUNetPlans'` | another trained variant of the same model, selected by any unique part of its name. `info` lists them with CV Dice, parameters and patch size; `info --variant X` shows that variant's per-label CV Dice. `nnUNetPlans` has the smallest network and is usually the fastest; ResEnc M and L share a larger network, L with larger patches |
| `-device cpu` / `device='cpu'` (or `cuda`, `mps`) | the device; without one it takes a CUDA GPU if there is one, else Apple MPS, else the CPU (much slower: combine with the options above) |

When speed matters, step by step: `-step_size 0.7` (or `0.8` for the most speed) first, then a smaller variant if
it is still too slow. Small structures are affected most. If a result looks doubtful where it matters (an unclear
boundary, an unexpected finding), rerun that case with `--tta -f 0 1 2 3 4` before reporting.

A model runs the network trained on all training cases (`fold all`) if there is one, otherwise the 5
cross-validation networks as an ensemble; `info` says which. The CV Dice always comes from the 5 cross-validation
networks with test-time mirroring, on cases they did not see. A few models were never cross-validated (only `fold all`): they have no CV Dice
(shown as n/a) and their card says so.

From Python:

```python
from nnunetv2.hub import load

with load('kits2019', tta=True, folds=(0, 1, 2, 3, 4)) as model:  # options as in the table, all optional
    seg = model.predict('image.nii.gz')                 # numpy array with the label values from `info`
    model.predict('image.nii.gz', output='seg.nii.gz')  # or write a file
    model.predict_batch(['a.nii.gz', 'b.nii.gz'], ['a_seg.nii.gz', 'b_seg.nii.gz'])  # many cases, overlapped
    print(model.describe())                             # model, licenses, what to cite
```

## 4. Check and use the result

- The output is a label map on the grid of the input image: 0 is background, the other values are listed by `info`.
  Labels do not overlap, so a structure inside another is cut out of it: a "kidney" label next to a "kidney tumor"
  label is the kidney without the tumor, and the whole kidney is both together. Read the label names and the
  description in `info` before reporting volumes.
- Small stray specks of a label are common. Mention them if they matter for the user's question; remove them (e.g.
  keep the largest connected components) only if the user wants clean masks, and say so.
- CV Dice is nnU-Net's cross-validation Dice averaged over the labels; small and rare labels count as much as large
  ones, and it is not comparable with challenge metrics. Look at the per-label value of the structure you need.
- A model marked `[non-public data]` was cross-validated on data that is not public, so nobody can check its CV Dice.
  Say so when you report it.
- Check before reporting: is the structure where it should be, in one piece if it should be, with plausible
  intensities (e.g. Hounsfield units in CT)? Does it touch the edge of the image (then it is cut off)? Report failures
  to the user rather than passing them on.

### Look at it

```bash
nnUNetv2_hub view image.nii.gz seg.nii.gz                          # three views through the labels
nnUNetv2_hub view image.nii.gz seg.nii.gz --at 120 260 85          # through another point
nnUNetv2_hub view image.nii.gz seg.nii.gz --label 2 --crop --style contour   # zoom to one label, outlines only
nnUNetv2_hub view image.nii.gz seg.nii.gz --3d                     # the labels in 3D
nnUNetv2_hub view image.nii.gz seg.nii.gz --3d --label 2           # label 2 alone in 3D, the others faint
```

Render views only when the user asks to see the result, or when the checks above give a reason to look closer (a
label in more pieces than it should be, an implausible volume, a structure at the image edge). `view` writes one PNG
(next to the segmentation unless `-o` is given; it prints the path): an axial, a coronal and a sagittal slice through
one point, in radiological orientation (patient right on the left, anterior and superior up), with the labels overlaid
and dashed lines where the other two planes cut. Open the PNG and look at it. It also prints each label's volume,
number of connected components (voxels touching at a face, edge or corner belong together), centroid and bounding
box.

- The numbers on the axes, the point in the title, `--at`, and the centroids and bounding boxes are all voxel
  indices (i, j, k) of the image file. To look somewhere else, read the indices off the axes or the label list and
  pass them to `--at`.
- `--label N` centers the views on label N, `--crop` zooms to it. Check the centroid or bounding box of labels with
  several components, and of anything that seems misplaced.
- `--style contour` draws only the outlines, to judge whether boundaries follow the image. `--window` sets the gray
  values (`soft`, `lung`, `bone`, `brain` for CT, or `LOW,HIGH`).
- `--3d` shows the labels as surfaces, with the same three slices through the same point, from the front, the
  patient's left side, the top and obliquely. The surfaces are lightly smoothed, but every piece is kept (none is
  removed or merged). Labels are see-through, so that labels inside others show (a tumor core inside edema). Use it
  to judge shape and completeness and to find stray pieces, for example when a label has more components than it
  should.
- When a label you care about is hidden or hard to make out among the others in 3D (airways inside the lungs, a
  small structure next to a large one), render it on its own: `--3d --label N` draws it solid and the others as
  faint gray context, `--crop` zooms to it. `--opacity 1` makes all labels solid. Labels are drawn in front of the
  slices, so judge boundaries in the 2D view. 3D takes longer than the 2D view, the more so the larger the labels.
- Label names come from the model; pass `--model` if the segmentation was not written by `predict`.
- If the anatomy looks mirrored or upside down in all three views, the image file's orientation header is probably
  wrong. Say so; the model sees the voxels the same way it saw its training data.
- Volumes: number of voxels with the label times the voxel volume (product of the output's spacing, in mm³; divide
  by 1000 for ml). Thick slices make the volume coarse, and a structure cut off at the image edge is underestimated.

```python
import numpy as np, SimpleITK as sitk
seg = sitk.ReadImage('seg.nii.gz')
ml = (sitk.GetArrayFromImage(seg) == 1).sum() * np.prod(seg.GetSpacing()) / 1000
```

## 5. Tell the user

Name the model (short name and repo) and its weights license. Many weights are CC BY-NC, which means non-commercial
use only. Pass on obligations and a required acknowledgement if `info` lists them, and say so if the training data
has no published license. Give the citations: `info` and every prediction print the full list (nnU-Net, the model's
own papers and the training dataset), and `<output>_provenance.json` has it too.
