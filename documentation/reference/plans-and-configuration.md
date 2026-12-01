# Plans and Configuration Reference

This page is the concise reference for `nnUNetPlans.json` and configuration-level customization.

## What a plans file does

The plans file defines how nnU-Net preprocesses the dataset and how each configuration is trained.

It contains:

- global dataset-level settings
- one or more named configurations under `configurations`

## Important global fields

- `image_reader_writer`: reader/writer class used for this dataset
- `label_manager`: label-handling class
- `transpose_forward` and `transpose_backward`: axis reordering used internally
- `dataset_name`: dataset identity metadata

## Important configuration fields

- `spacing`: target spacing
- `patch_size`: training patch size
- `batch_size`: batch size
- `data_identifier`: name of the corresponding preprocessed data folder
- `preprocessor_name`: preprocessor class
- `normalization_schemes`: normalization mapping per channel
- `network_arch_class_name`: architecture class
- `conv_kernel_sizes`: encoder kernel layout
- `n_conv_per_stage_encoder`
- `n_conv_per_stage_decoder`
- `num_pool_per_axis`
- `pool_op_kernel_sizes`

## Special configuration relationships

- `inherits_from`: reuse another configuration and override selected fields
- `previous_stage`: previous stage of a cascade
- `next_stage`: next stage of a cascade

## When you must rerun preprocessing

You generally need to rerun preprocessing if you change anything that affects the prepared data, for example:

- `spacing`
- `preprocessor_name`
- `normalization_schemes`
- resampling functions
- any change that requires a new `data_identifier`

You generally do not need to rerun preprocessing for training-only changes such as:

- `batch_size`
- some architecture-only settings that still reuse the same prepared data

## Common customization patterns

### Increase batch size

```json
"3d_fullres_bs40": {
  "inherits_from": "3d_fullres",
  "batch_size": 40
}
```

### Add a custom preprocessor

```json
"3d_fullres_custom_preproc": {
  "inherits_from": "3d_fullres",
  "preprocessor_name": "MyPreprocessor",
  "data_identifier": "3d_fullres_custom_preproc"
}
```

### Change target spacing

```json
"3d_fullres_custom_spacing": {
  "inherits_from": "3d_fullres",
  "spacing": [1.0, 1.0, 2.5],
  "data_identifier": "3d_fullres_custom_spacing"
}
```

### Use an architecture from your own package

`architecture.network_class_name` and the classes listed in `architecture._kw_requires_import` (`conv_op`,
`norm_op`, `nonlin`, ...) are import paths. Plans files come with every shared model, and importing a module runs its
code. So nnU-Net only imports these classes from torch, dynamic_network_architectures, nnunetv2, packages registered
as nnU-Net plugins and packages that are already imported (by your trainer, for example), and only accepts
`torch.nn.Module` classes.

To use an architecture from your own package, register the package in its `pyproject.toml` and reinstall it
(`pip install -e .` is enough):

```toml
[project.entry-points."nnunetv2.plugins"]
my_package = "my_package"
```

The value is the package (or module) nnU-Net may import from, everything below it included. For code that is not
installed as a package, list it in an environment variable instead (comma-separated):

```bash
export nnUNet_trusted_packages=my_package
```

Trusting a package means that plans files can create any `nn.Module` class in it, with arguments of their choosing.

## Related pages

- [Train models](../how-to/train-models.md)
- [Intensity normalization in nnU-Net](../explanation_normalization.md)
- [Extending nnU-Net](../extending_nnunet.md)

## Detailed legacy page

- [Modifying the nnU-Net configurations](../explanation_plans_files.md)
