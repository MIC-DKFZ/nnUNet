"""
How nnU-Net stores Python data in files without pickle.

nnU-Net folders (preprocessed data, predictions, trained models) get shared, and loading a pickle runs whatever code
the file asks for. So nnU-Net writes no pickles:
- case properties (spacing, crop box, reader metadata, ...) go to `<case>_properties.json` (save_properties,
  load_properties). Checkpoints are safetensors files (checkpoints.py).
- both use the same JSON encoding (TaggedJSONEncoder, decode_tagged_json): Python types that JSON has no notion of
  (tuples, numpy scalars and arrays, dicts with non-string keys, OrderedDicts, torch.device, torch.dtype) are written
  as small tagged objects (`{"$type": "tuple", "items": [...]}`), so loading gives back the same data, types
  included. Anything else (custom classes, ...) cannot be stored and raises a ValueError naming the entries.

Files written by older nnU-Net versions are pickles (`<case>.pkl`, `postprocessing.pkl`, `.pth` checkpoints). They are
still read, but restricted: only plain data and numpy arrays and scalars (and tensors, for .pth) are rebuilt
(load_pickle_restricted, torch_load_restricted). A file that asks for anything else is refused with an
UntrustedPickleError naming what it asked for. If you trust such a file, set the environment variable
nnUNet_allow_unsafe_pickle=1 to load it without restriction.
"""
import json
import os
import pickle
import types
from collections import OrderedDict
from typing import Any, Callable, Iterable, List, Optional, Tuple

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import load_json

TAG = '$type'

PROPERTIES_SUFFIX = '_properties.json'
LEGACY_PROPERTIES_SUFFIX = '.pkl'

UNSAFE_PICKLE_ENV_VAR = 'nnUNet_allow_unsafe_pickle'


class TaggedJSONEncoder:
    """
    Turns data into something json.dumps can write (see the module docstring). Entries that cannot be stored are
    collected in `unsupported` (their paths, for the error message) and encoded as None, so that one pass finds all
    of them.
    """

    def __init__(self):
        self.unsupported: List[str] = []

    def encode(self, x: Any, path: tuple = ()):
        t = type(x)
        if x is None or t in (bool, int, float, str):
            return x
        if isinstance(x, np.generic):  # before anything else: np.float64 is a subclass of float
            if not is_plain_numpy_dtype(x.dtype):
                self.unsupported.append(f'{path_str(path)}: numpy {x.dtype}')
                return None
            return {TAG: 'numpy', 'dtype': x.dtype.name, 'value': x.item()}
        if t is np.ndarray:
            return self.encode_ndarray(x, path)
        if t is list:
            if len(x) > 0 and isinstance(x[0], np.generic) and is_plain_numpy_dtype(x[0].dtype) and \
                    all(type(v) is type(x[0]) for v in x):
                # the logger's histories (per-class Dice of every epoch, ...): one tag for the whole list instead of
                # one per value, which would make them about three times larger
                return {TAG: 'numpy_list', 'dtype': x[0].dtype.name, 'values': [v.item() for v in x]}
            return [self.encode(v, path + (i,)) for i, v in enumerate(x)]
        if t is tuple:
            return {TAG: 'tuple', 'items': [self.encode(v, path + (i,)) for i, v in enumerate(x)]}
        if t in (dict, OrderedDict):
            if t is dict and TAG not in x and all(type(k) is str for k in x.keys()):
                return {k: self.encode(v, path + (k,)) for k, v in x.items()}
            items = [[self.encode(k, path + ('<key>',)), self.encode(v, path + (k,))] for k, v in x.items()]
            encoded = {TAG: 'OrderedDict' if t is OrderedDict else 'dict', 'items': items}
            if t is OrderedDict and vars(x):
                # state_dict() stores the modules' versions in the attribute _metadata, and load_state_dict passes
                # them on to the modules
                encoded['attributes'] = self.encode(vars(x), path + ('<attributes>',))
            return encoded
        if t is torch.device:
            return {TAG: 'torch.device', 'value': str(x)}
        if t is torch.dtype:
            return {TAG: 'torch.dtype', 'value': str(x).split('.')[-1]}
        self.unsupported.append(f'{path_str(path)}: {t.__module__}.{t.__qualname__}')
        return None

    def encode_ndarray(self, x: np.ndarray, path: tuple):
        if not is_plain_numpy_dtype(x.dtype):
            self.unsupported.append(f'{path_str(path)}: numpy array of {x.dtype}')
            return None
        return {TAG: 'ndarray', 'dtype': x.dtype.name, 'shape': list(x.shape), 'values': x.ravel().tolist()}


def is_plain_numpy_dtype(dtype: np.dtype) -> bool:
    # bool, int, uint, float of at most 64 bit: item() gives a Python value that converts back exactly
    return dtype.kind in 'biuf' and dtype.itemsize <= 8


def path_str(path: tuple) -> str:
    return '/'.join(str(p) for p in path) if path else '<root>'


def decode_tagged_json(obj: Any, get_tensor: Optional[Callable[[str], torch.Tensor]] = None):
    """
    Inverse of TaggedJSONEncoder.encode. get_tensor resolves the tensor references of checkpoints (checkpoints.py);
    without it, data that references tensors cannot be decoded.
    """
    if isinstance(obj, list):
        return [decode_tagged_json(v, get_tensor) for v in obj]
    if not isinstance(obj, dict):
        return obj
    tag = obj.get(TAG)
    if tag is None:
        return {k: decode_tagged_json(v, get_tensor) for k, v in obj.items()}
    if tag == 'tensor':
        if get_tensor is None:
            raise ValueError('This data references a tensor, but there is no tensor storage to read it from')
        return get_tensor(obj['name'])
    if tag == 'tuple':
        return tuple(decode_tagged_json(v, get_tensor) for v in obj['items'])
    if tag in ('dict', 'OrderedDict'):
        items = [(decode_tagged_json(k, get_tensor), decode_tagged_json(v, get_tensor)) for k, v in obj['items']]
        if tag == 'dict':
            return dict(items)
        result = OrderedDict(items)
        for k, v in decode_tagged_json(obj.get('attributes', {}), get_tensor).items():
            setattr(result, k, v)
        return result
    if tag == 'ndarray' and 'tensor' in obj:  # a checkpoint's array, stored as a tensor
        return decode_tagged_json(obj['tensor'], get_tensor).cpu().numpy()
    if tag in ('numpy', 'numpy_list', 'ndarray'):
        dtype = np.dtype(obj['dtype'])
        if not is_plain_numpy_dtype(dtype):
            raise ValueError(f'Unsupported numpy dtype: {dtype}')
        if tag == 'numpy':
            return dtype.type(obj['value'])
        if tag == 'numpy_list':
            return [dtype.type(v) for v in obj['values']]
        return np.array(obj['values'], dtype=dtype).reshape(obj['shape'])
    if tag == 'torch.device':
        return torch.device(obj['value'])
    if tag == 'torch.dtype':
        dtype = getattr(torch, obj['value'], None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f'Unknown torch dtype: {obj["value"]}')
        return dtype
    raise ValueError(f'Unknown type tag: {tag}')


def save_properties(properties: dict, filename_truncated: str) -> None:
    """
    Writes a case's properties to `<filename_truncated>_properties.json` (compact JSON, see the module docstring) and
    removes a `<filename_truncated>.pkl` an older nnU-Net version left there, which would no longer match. Raises
    ValueError, before writing anything, if the properties hold something other than plain data.
    """
    encoder = TaggedJSONEncoder()
    encoded = encoder.encode(properties)
    if encoder.unsupported:
        raise ValueError(f'The properties of {filename_truncated} cannot be saved: case properties can only hold '
                         f'plain data (None, bool, int, float, str, list, tuple, dict, numpy scalars and arrays), but '
                         f'these entries are something else:\n' + '\n'.join(encoder.unsupported) + '\nIf they come '
                         f'from a custom image reader, store them as plain data instead.')
    with open(filename_truncated + PROPERTIES_SUFFIX, 'w') as f:
        json.dump(encoded, f, separators=(',', ':'))
    try:
        os.remove(filename_truncated + LEGACY_PROPERTIES_SUFFIX)
    except FileNotFoundError:
        pass


def _mtime(filename: str) -> Optional[float]:
    try:
        return os.stat(filename).st_mtime
    except FileNotFoundError:
        return None


def load_properties(filename_truncated: str) -> dict:
    """
    Reads the properties of the case `filename_truncated` (its path without file ending): from
    `<filename_truncated>_properties.json`, or, for data written by older nnU-Net versions, from
    `<filename_truncated>.pkl` (with load_pickle_restricted). If both exist, an older version wrote into the same folder
    after this one, and the newer file is used.
    """
    json_file, pkl_file = filename_truncated + PROPERTIES_SUFFIX, filename_truncated + LEGACY_PROPERTIES_SUFFIX
    json_time, pkl_time = _mtime(json_file), _mtime(pkl_file)
    if json_time is not None and (pkl_time is None or json_time >= pkl_time):
        return decode_tagged_json(load_json(json_file))
    if pkl_time is not None:
        return load_pickle_restricted(pkl_file)
    raise FileNotFoundError(f'No case properties found: neither {json_file} nor {pkl_file} exists')


class UntrustedPickleError(pickle.UnpicklingError):
    pass


def _unsafe_pickle_allowed() -> bool:
    return os.environ.get(UNSAFE_PICKLE_ENV_VAR, '').lower() in ('true', '1', 't')


def _untrusted_pickle_message(filename: str, what: str) -> str:
    return (f'{filename} was not loaded: {what.rstrip(".")}. nnU-Net only loads plain data, numpy arrays and tensors '
            f'from pickle files (written by older nnU-Net versions), because loading a pickle can run any code the '
            f'file contains. If you trust this file, set the environment variable {UNSAFE_PICKLE_ENV_VAR}=1 to load '
            f'it without restriction.')


# numpy has moved its internals from numpy.core to numpy._core (2.0), and pickles name whichever the writing version had
_NUMPY_CORES = ('core', '_core')
_NUMPY_SCALAR_GLOBALS = frozenset([('numpy', 'dtype')] +
                                  [(f'numpy.{core}.multiarray', 'scalar') for core in _NUMPY_CORES])

# Everything nnU-Net's own pickles need, besides the builtin types (dict, list, tuple, str, ...), which pickle creates
# without asking find_class
_SAFE_PICKLE_GLOBALS = _NUMPY_SCALAR_GLOBALS | frozenset(
    [('numpy', 'ndarray'), ('collections', 'OrderedDict')] +
    [(f'numpy.{core}.{module}', name) for core in _NUMPY_CORES for module, name in
     (('multiarray', '_reconstruct'), ('numeric', '_frombuffer'))]
)


class _RestrictedUnpickler(pickle.Unpickler):
    filename = ''
    allowed = _SAFE_PICKLE_GLOBALS

    def find_class(self, module: str, name: str):
        if (module, name) in self.allowed:
            return super().find_class(module, name)
        raise UntrustedPickleError(_untrusted_pickle_message(self.filename, f'it asks for {module}.{name}'))


def load_pickle_restricted(filename: str, extra_globals: Iterable[Tuple[str, str]] = ()) -> Any:
    """
    Loads a pickle written by an older nnU-Net version, rebuilding only plain data and numpy arrays and scalars
    (plus `extra_globals`, as (module, name) pairs). Raises UntrustedPickleError if the file asks for anything else,
    unless the environment variable nnUNet_allow_unsafe_pickle is set.
    """
    with open(filename, 'rb') as f:
        if _unsafe_pickle_allowed():
            return pickle.load(f)
        unpickler = _RestrictedUnpickler(f)
        unpickler.filename = filename
        if extra_globals:
            unpickler.allowed = _SAFE_PICKLE_GLOBALS.union(extra_globals)
        return unpickler.load()


# torch.load(weights_only=True) can be tricked into running code up to torch 2.5.1 (CVE-2025-32434), so older torch
# versions get nnU-Net's own restricted unpickler instead (_torch_load_with_own_unpickler)
TORCH_WEIGHTS_ONLY_IS_SAFE = torch.__version__ >= (2, 6)

# What .pth checkpoints may contain: tensors, plain data and numpy scalars, as with torch's weights_only unpickler and
# _torch_safe_globals (numpy arrays are not among them). torch creates the storages behind the tensors itself, and
# dtypes only show up as values (torch pickles them by name)
_TORCH_PICKLE_GLOBALS = _NUMPY_SCALAR_GLOBALS | frozenset(
    [('torch._utils', '_rebuild_tensor_v2'), ('torch._utils', '_rebuild_parameter'), ('torch', 'device'),
     ('torch', 'Size'), ('collections', 'OrderedDict')] +
    [('torch', name) for name in ('bool', 'uint8', 'int8', 'int16', 'int32', 'int64', 'float16', 'bfloat16', 'float32',
                                  'float64', 'complex64', 'complex128')]
)


class _RestrictedTorchUnpickler(_RestrictedUnpickler):
    """torch.load subclasses this (it creates the storages) and creates it with (file, encoding=...) itself."""
    allowed = _TORCH_PICKLE_GLOBALS

    def find_class(self, module: str, name: str):
        # pickle protocol 2, which torch.save uses, stores bytes (numpy scalars, for example) as
        # _codecs.encode(<str>, 'latin1'). Nothing else gets a codec
        if (module, name) == ('_codecs', 'encode'):
            return self._encode_latin1
        return super().find_class(module, name)

    def _encode_latin1(self, text, encoding):
        if not (isinstance(text, str) and encoding == 'latin1'):
            raise UntrustedPickleError(_untrusted_pickle_message(self.filename, f'it asks for _codecs.encode with '
                                                                                f'{type(text).__name__}, {encoding!r}'))
        return text.encode('latin1')


def _torch_load_with_own_unpickler(filename: str, **kwargs) -> Any:
    """
    torch.load with _RestrictedTorchUnpickler as its pickle module (for torch < 2.6, see TORCH_WEIGHTS_ONLY_IS_SAFE).
    torch.load hands TorchScript archives to torch.jit.load and reads its legacy formats (before torch 1.6) with
    other code, which is how weights_only=True was bypassed in torch < 2.6. So these are refused up front, with the
    functions torch.load uses to tell them apart. nnU-Net checkpoints are always zip files written by torch.save.
    """
    with open(filename, 'rb') as f:
        if not torch.serialization._is_zipfile(f):
            raise UntrustedPickleError(_untrusted_pickle_message(filename,
                                                                 'it is not a zip file written by torch.save'))
        with torch.serialization._open_zipfile_reader(f) as zip_file:
            if torch.serialization._is_torchscript_zip(zip_file):
                raise UntrustedPickleError(_untrusted_pickle_message(filename, 'it is a TorchScript archive'))
    pickle_module = types.ModuleType('nnunetv2_restricted_pickle')  # no load(): only the legacy formats would use it
    pickle_module.Unpickler = type('Unpickler', (_RestrictedTorchUnpickler,), {'filename': filename})
    return torch.load(filename, weights_only=False, pickle_module=pickle_module, **kwargs)


def _torch_safe_globals() -> list:
    """
    What legacy .pth checkpoints need besides the tensors and plain data that torch.load(weights_only=True) allows
    anyway: numpy scalars (nnU-Net logged np.float64 values) and their dtypes (_NUMPY_SCALAR_GLOBALS, as objects).
    """
    # numpy 1.25 and 1.26 also have a numpy._core package, a stub that does not load multiarray: ask the version
    if np.lib.NumpyVersion(np.__version__) >= '2.0.0':
        scalar = np._core.multiarray.scalar
    else:
        scalar = np.core.multiarray.scalar
    dtype_classes = {type(np.dtype(c)) for c in np.typecodes['AllInteger'] + np.typecodes['Float'] + '?'}

    # torch finds an allowed global by its __module__ and __qualname__. Checkpoints written with the other numpy major
    # name the scalar function under the other module, so that name gets a stand-in
    def scalar_under_other_name(*args):
        return scalar(*args)
    other_core = 'core' if scalar.__module__ == 'numpy._core.multiarray' else '_core'
    scalar_under_other_name.__module__ = f'numpy.{other_core}.multiarray'
    scalar_under_other_name.__name__ = scalar_under_other_name.__qualname__ = 'scalar'
    return [scalar, scalar_under_other_name, np.dtype, *dtype_classes]


def torch_load_restricted(filename: str, **kwargs) -> Any:
    """
    torch.load for .pth checkpoints (older nnU-Net versions, nnssl pretrained weights), restricted to tensors and
    plain data plus the numpy scalars nnU-Net used to log: with torch's weights_only unpickler from torch 2.6 on, with
    nnU-Net's own before (see TORCH_WEIGHTS_ONLY_IS_SAFE). Raises UntrustedPickleError for a file that asks for more,
    unless the environment variable nnUNet_allow_unsafe_pickle is set.
    """
    if _unsafe_pickle_allowed():
        return torch.load(filename, weights_only=False, **kwargs)
    if not TORCH_WEIGHTS_ONLY_IS_SAFE:
        return _torch_load_with_own_unpickler(filename, **kwargs)
    try:
        with torch.serialization.safe_globals(_torch_safe_globals()):
            return torch.load(filename, weights_only=True, **kwargs)
    except pickle.UnpicklingError as e:
        if 'weights only load failed' not in str(e).lower():  # a broken file, not a refused one
            raise
        # torch's message is long and mostly about weights_only. Keep the line that says what the file asked for
        reason = next((line.strip() for line in str(e).splitlines() if 'unsupported' in line.lower()),
                      'it contains something other than tensors and plain data')
        raise UntrustedPickleError(_untrusted_pickle_message(filename, reason)) from e
