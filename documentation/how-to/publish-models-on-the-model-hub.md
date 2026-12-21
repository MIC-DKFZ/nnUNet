# Publish Models on the nnU-Net Model Hub

This page is for people who trained nnU-Net models, on a public dataset or on their own non-public data, and want
others to be able to use them through `nnUNetv2_hub`. To use models from the hub, see [Use pretrained models from the model hub](use-the-model-hub.md).

Publishing community models is new. If something does not work as described here, please open an issue or a pull
request on [GitHub](https://github.com/MIC-DKFZ/nnUNet).

## How the hub is organized

- **Model repos.** Each model is a Hugging Face model repo, hosted by whoever trained it: your models stay in your own
  account or organization. A repo holds one dataset's trained models (one or more variants, for example ResEnc M and
  ResEnc L), their cross-validation predictions, and two short hand-written files about the data and the model.
- **The registry** ([MIC-DKFZ/nnUNet_hub](https://huggingface.co/datasets/MIC-DKFZ/nnUNet_hub), a Hugging Face
  dataset repo) lists which model repos belong to the hub, each pinned to one commit, and holds a card and the
  canonical cross-validation splits for every dataset. `nnUNetv2_hub search`, `info` and `predict` read it.
- **Tiers.** Models of the nnU-Net team (MIC-DKFZ) are *official*. Everyone else's are *community* models: you host
  them, the nnU-Net team reviews the registration and adds them to the registry.

## What a model needs

- A complete 5-fold cross-validation (`fold_0` to `fold_4`), each fold with `checkpoint_final` and its validation
  predictions (`validation/summary.json` and the predicted files). A model trained on all cases (`fold_all`) is
  optional; if present, it is what `predict` runs.
- Datasets are identified on the hub by their short name (`kits2019`), not by your nnU-Net dataset name, which only
  names a folder in your repo. If the dataset is already on the hub, train on exactly its cases with its splits: take
  `datasets/<short name>/splits_final.json` from the registry and put it into `nnUNet_preprocessed/<your dataset
  name>/` before training. Different data (other cases, changed labels) is a different dataset with its own short
  name. The first model of a dataset makes its splits the canonical ones.
- A dataset whose license allows sharing models trained on it. The cross-validation predictions (segmentations of the
  training cases, under their case identifiers) are published too, so the license must allow that. For in-house or
  other non-public data, see [Models trained on non-public data](#models-trained-on-non-public-data).
- Any configuration except the cascade (`3d_cascade_fullres`) can be packaged.
- A trainer that is part of nnU-Net, or one of these:
  - an nnU-Net trainer that builds the same network for inference (`inference_trainer` in `hub.yaml`, e.g.
    `{MyTrainer: nnUNetTrainer}`). `package` checks that it gives the same outputs with your weights and stores it in
    the checkpoints, so users need nothing but nnU-Net;
  - a description of where your trainer lives and how to set it up (`external_trainer`). Users are told and have to
    set it up themselves; the hub never installs code. See
    [Share models trained with a custom trainer](share-models-with-custom-trainers.md).

## 1. Package

```bash
nnUNetv2_hub package -d DATASET_NAME_OR_ID -o OUTPUT_FOLDER
```

This reads the trained models from `nnUNet_results` (and, if available, the dataset's `dataset.json` and a preview
case from `nnUNet_raw`). The first run writes two templates into the output folder, pre-filled from `dataset.json`:

- `dataset.yaml`, facts about the training data: the dataset's short name, which identifies it on the hub and is what
  users type (the name people know, in lowercase letters, digits and hyphens; the full year for datasets with yearly
  editions, `kits2019`; the task for challenges with several, `brats2024-goat`; an existing short name only for
  exactly the same cases and splits), a description, the source and its URL, the license (and per source, if the data
  comes from several), obligations and a required acknowledgement sentence if the license has them, citations, a
  readable name for every label, and `data_changes`: every change you made compared to the source (labels merged or
  redrawn, cases left out, grouped splits). Write `none` if nothing was changed.
- `hub.yaml`, facts about the model: the weights license (it inherits NC and SA terms from the data license; an ND
  data license restricts the data, not models trained on it), optionally a recommended variant, the trainer mapping
  for custom trainers, and papers to cite for the model itself.

Replace every `TODO` and run the same command again. Packaging then checks every variant and writes the folder that
becomes the model repo: the weights, plans and validation predictions of every variant, the splits, the generated
model card (`README.md`) and `model_info.json` with the cross-validation results. Without `--variants`, every variant
with a complete cross-validation is packaged.

The weights of conv and linear layers are stored in fp16 when that gives bitwise identical predictions on the GPU,
which halves the download. `--keep-fp32` keeps everything in fp32.

## 2. Upload

Log in to Hugging Face first (`hf auth login`, with a token that can write to your account or organization), then:

```bash
nnUNetv2_hub upload OUTPUT_FOLDER --repo-id YOUR_NAME/nnUNet_<short name>
```

Repos are created private unless you pass `--public`. Others can only use the model once the repo is public.
Uploading again to the same repo adds a new commit.

## 3. Register

```bash
nnUNetv2_hub register --repo-id YOUR_NAME/nnUNet_<short name>
```

`register` pins the model to the repo's current commit (or `--revision`) and opens a pull request against the
registry. A model with the short name of a registered dataset must have been trained on exactly its cases and
splits, otherwise `register` refuses it. The nnU-Net team reviews the pull request (license, data changes, model card). Once it is
merged, the model shows up in `nnUNetv2_hub search` as a community model.

To publish a new version of your model, upload it and register again: the registry only follows your repo when a
new commit is registered. `--update-dataset` replaces the registered `dataset.yaml` of the dataset with yours, for
example to correct a description; this also goes through review.

## Models trained on non-public data

Models trained on in-house or other non-public data can be published too. They need the same complete 5-fold
cross-validation as every other model. Package them with `--private-data`:

```bash
nnUNetv2_hub package -d DATASET_NAME_OR_ID -o OUTPUT_FOLDER --private-data
```

The `dataset.yaml` template then says `private_data: true` and asks three questions:

- `data_permission`: who allowed publishing models trained on this data, for example the data protection office or
  the ethics board of your institution, with a reference.
- `share_predictions`: whether the cross-validation predictions are published, as for public data. With `true` the
  repo holds the segmentations of the training cases (named by case identifier), the per-case results, the splits and
  the dataset fingerprint (the size and spacing of every case). With `false` it holds only the cross-validation
  results averaged over the cases, per label, pooled and per fold.
- `preview`: whether the model card shows one slice of a validation case, with the image, the reference segmentation
  and the prediction. This publishes an image of the data, and it needs `share_predictions: true`.

Publish only what the permission covers. Either way, packaging checks the complete cross-validation on your machine,
and the CV Dice is computed as for every other model. The source URL is optional (a paper or page that describes the
data, if there is one). The data license is `non-public`, or the name of the terms the data is under, and you choose
the license of the weights.

`search`, `info` and the model card mark these models as trained on non-public data, since nobody else can check or
reproduce their results. Without shared predictions the splits are not published either, so the model is a dataset of
its own on the hub and no other model can join it. The nnU-Net team reviews the registration like any other.

`--private-data` is newer than nnU-Net 2.9.0. Until the next release, install nnU-Net from GitHub to use it:
`pip install git+https://github.com/MIC-DKFZ/nnUNet.git`.
