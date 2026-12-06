import os
import pydoc
import sys
import warnings
from importlib.metadata import entry_points
from typing import Tuple, Union

import torch
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from batchgenerators.utilities.file_and_folder_operations import join

_ALWAYS_TRUSTED_PACKAGES = ('torch', 'dynamic_network_architectures', 'nnunetv2')
PLUGIN_ENTRY_POINT_GROUP = 'nnunetv2.plugins'
TRUSTED_PACKAGES_ENV_VAR = 'nnUNet_trusted_packages'


def trusted_packages() -> Tuple[str, ...]:
    """
    The packages (or modules) whose classes plans files may name, each including everything below it:
    - torch, dynamic_network_architectures and nnunetv2
    - installed packages that register as nnU-Net plugins, in their pyproject.toml:
          [project.entry-points."nnunetv2.plugins"]
          my_package = "my_package"
    - those listed, comma-separated, in the environment variable nnUNet_trusted_packages (for code that is not
      installed as a package)
    """
    plugins = tuple(ep.module for ep in entry_points(group=PLUGIN_ENTRY_POINT_GROUP))  # metadata only, no import
    from_env = (i.strip() for i in os.environ.get(TRUSTED_PACKAGES_ENV_VAR, '').split(','))
    return _ALWAYS_TRUSTED_PACKAGES + plugins + tuple(i for i in from_env if i)


def check_is_module_class(obj, name: str) -> None:
    """Raises ValueError unless obj (located from the plans entry `name`) is an nn.Module class."""
    if not (isinstance(obj, type) and issubclass(obj, torch.nn.Module)):
        raise ValueError(f'The plans name {name!r} for the network architecture, which is not a torch.nn.Module '
                         f'class. nnU-Net only instantiates nn.Module classes from plans files, because these files '
                         f'get shared and anything else could run arbitrary code. To use something else, build the '
                         f'network in your trainer (override build_network_architecture).')


def locate_module_class(name: str):
    """
    The nn.Module class a plans file names (`"network_class_name"`, `"conv_op"`, ...), or None if it cannot be found.

    Plans files come with every shared model, so they must not be able to run code:
    - importing a module runs it. Only modules of trusted packages (see trusted_packages) or of packages that are
      already imported (for example by a custom trainer) are imported, and none whose name starts with `_`
      (`__main__` runs a program).
    - the classes are called with arguments from the plans, and anything but an nn.Module class could do anything when
      called (`"nonlin": "os.system"`, `"nonlin_kwargs": {"command": ...}`).
    Raises ValueError otherwise.
    """
    parts = name.split('.')
    if any(p.startswith('_') for p in parts):
        raise ValueError(f'The plans name {name!r} for the network architecture. nnU-Net does not import modules whose '
                         f'name starts with _ for plans files, because these files get shared and importing a module '
                         f'runs its code.')
    if parts[0] not in sys.modules and not any(name.startswith(p + '.') for p in trusted_packages()):
        raise ValueError(f'The plans name {name!r} for the network architecture, but {parts[0]} is not a package '
                         f'nnU-Net trusts. Plans files get shared and importing a module runs its code, so nnU-Net '
                         f'only imports the classes they name from {", ".join(_ALWAYS_TRUSTED_PACKAGES)}, packages '
                         f'registered as nnU-Net plugins and packages that are already imported. If you trust '
                         f'{parts[0]}, register it as a plugin (entry point group "{PLUGIN_ENTRY_POINT_GROUP}" in its '
                         f'pyproject.toml) or set the environment variable {TRUSTED_PACKAGES_ENV_VAR}={parts[0]}. See '
                         f'documentation/reference/plans-and-configuration.md.')
    located = pydoc.locate(name)
    if located is not None:  # not found: passed on as None, as before
        check_is_module_class(located, name)
    return located


def get_network_from_plans(arch_class_name, arch_kwargs, arch_kwargs_req_import, input_channels, output_channels,
                           allow_init=True, deep_supervision: Union[bool, None] = None):
    network_class = arch_class_name
    architecture_kwargs = dict(**arch_kwargs)

    # resolve each distinct import string only once (per-stage lists frequently repeat the same class)
    _resolved = {}

    def _locate(s):
        if s is None:
            return None
        if s not in _resolved:
            _resolved[s] = locate_module_class(s)
        return _resolved[s]

    for ri in arch_kwargs_req_import:
        value = architecture_kwargs[ri]
        if value is None:
            continue
        # some kwargs (for example per-stage block classes) are lists of import strings
        if isinstance(value, (list, tuple)):
            architecture_kwargs[ri] = [_locate(i) for i in value]
        else:
            architecture_kwargs[ri] = _locate(value)

    nw_class = locate_module_class(network_class)
    # sometimes things move around, this makes it so that we can at least recover some of that
    if nw_class is None:
        warnings.warn(f'Network class {network_class} not found. Attempting to locate it within '
                      f'dynamic_network_architectures.architectures...')
        import dynamic_network_architectures
        nw_class = recursive_find_python_class(join(dynamic_network_architectures.__path__[0], "architectures"),
                                               network_class.split(".")[-1],
                                               'dynamic_network_architectures.architectures')
        if nw_class is not None:
            print(f'FOUND IT: {nw_class}')
        else:
            raise ImportError('Network class could not be found, please check/correct your plans file')
        check_is_module_class(nw_class, network_class)

    if deep_supervision is not None:
        architecture_kwargs['deep_supervision'] = deep_supervision

    network = nw_class(
        input_channels=input_channels,
        num_classes=output_channels,
        **architecture_kwargs
    )

    if hasattr(network, 'initialize') and allow_init:
        network.apply(network.initialize)

    return network

if __name__ == "__main__":
    model = get_network_from_plans(
        arch_class_name="dynamic_network_architectures.architectures.unet.ResidualEncoderUNet",
        arch_kwargs={
            "n_stages": 7,
            "features_per_stage": [32, 64, 128, 256, 512, 512, 512],
            "conv_op": "torch.nn.modules.conv.Conv2d",
            "kernel_sizes": [[3, 3], [3, 3], [3, 3], [3, 3], [3, 3], [3, 3], [3, 3]],
            "strides": [[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            "n_blocks_per_stage": [1, 3, 4, 6, 6, 6, 6],
            "n_conv_per_stage_decoder": [1, 1, 1, 1, 1, 1],
            "conv_bias": True,
            "norm_op": "torch.nn.modules.instancenorm.InstanceNorm2d",
            "norm_op_kwargs": {"eps": 1e-05, "affine": True},
            "dropout_op": None,
            "dropout_op_kwargs": None,
            "nonlin": "torch.nn.LeakyReLU",
            "nonlin_kwargs": {"inplace": True},
        },
        arch_kwargs_req_import=["conv_op", "norm_op", "dropout_op", "nonlin"],
        input_channels=1,
        output_channels=4,
        allow_init=True,
        deep_supervision=True,
    )
    data = torch.rand((8, 1, 256, 256))
    target = torch.rand(size=(8, 1, 256, 256))
    outputs = model(data) # this should be a list of torch.Tensor
