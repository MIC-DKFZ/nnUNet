# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's private vulnerability reporting ("Report a vulnerability" in
the Security tab of [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet/security)), not in a public issue. Include
the nnU-Net version or commit, a minimal reproduction and what an attacker has to control for it to work.

nnU-Net is maintained by a research group without dedicated staff (see [CONTRIBUTING.md](CONTRIBUTING.md)), so
responses can take a while. Fixes go into the next release; older releases are not patched.

## What nnU-Net loads safely

nnU-Net is run on shared data and shared trained models, so reading a file must not run code from it. The following
are meant to be safe to load from untrusted sources. If a crafted file of one of these kinds can run code, that is a
vulnerability; please report it.

- **Checkpoints in `.safetensors` format.** They hold tensors plus JSON.
- **JSON files**: `plans.json`, `dataset.json`, `dataset_fingerprint.json`, `splits_final.json`,
  `postprocessing.json`, `<case>_properties.json`, `inference_information.json` and the like. Plans files name the
  classes the network is built from. nnU-Net only imports them from torch, dynamic_network_architectures, nnunetv2
  and packages you trust (see below), or from packages that are already imported, and only accepts `torch.nn.Module`
  classes.
- **Pickles written by older nnU-Net versions**: `.pth` checkpoints, `<case>.pkl` case properties,
  `postprocessing.pkl`. nnU-Net writes no pickles. It still reads these, but with a restricted unpickler that only
  rebuilds plain data and numpy arrays and scalars (`.pth`: tensors, plain data and numpy scalars), and refuses
  anything else (`UntrustedPickleError`). `.pth` files are loaded with `torch.load(weights_only=True)` from torch 2.6
  on and with nnU-Net's own restricted unpickler before, because torch's can be tricked into running code up to
  torch 2.5.1 (CVE-2025-32434).
- **Model zips** installed with `nnUNetv2_install_pretrained_model_from_zip`: their files are of the kinds above, and
  they are extracted into `nnUNet_results` only.
- **Images.** These are parsed by third-party libraries (SimpleITK, nibabel, tifffile, Pillow, ...). Vulnerabilities in
  those libraries belong to those projects.

## What is not safe, by design

The following amount to running code from whoever wrote it. Reports about them are not considered vulnerabilities in
nnU-Net.

- **Setting `nnUNet_allow_unsafe_pickle=1`.** It turns off the restricted unpickler, so that old pickles containing
  custom objects can be loaded. Only set it for files you trust.
- **Custom code**: trainers, image readers, planners, network architectures and anything else you install or put on
  your Python path. A trained model that needs a trainer class nnU-Net does not have also needs that code, and
  installing it means trusting its author.
- **Packages you trust for plans files**: packages registered as nnU-Net plugins (entry point group
  `nnunetv2.plugins`) and packages listed in `nnUNet_trusted_packages`. Plans files can create any `torch.nn.Module`
  class in them, with arguments of their choosing.
- **nnU-Net versions from before pickles were restricted**, which load pickles without restriction. Update.
- **Whatever controls the process**: command line arguments and environment variables. Downloads
  (`nnUNetv2_download_pretrained_model_by_url`) fetch from the URL you give.
- **Resource exhaustion.** Large or malformed images, datasets or plans can make nnU-Net use a lot of memory, disk
  space or time, or crash. That is not treated as a vulnerability.
- **Dataset conversion scripts** (`nnunetv2/dataset_conversion`) assume the official downloads of the datasets they
  convert.
