"""
Storing network weights in half precision for the hub.

nnU-Net's GPU inference runs under fp16 autocast. Autocast casts the weights of convolutions, transposed convolutions
and linear layers to fp16 right before using them, with the same rounding as `.half()`. Storing exactly these weights
in fp16 therefore gives bitwise identical GPU predictions at half the file size (these weights are over 99.7% of the
bytes of our UNets and 96% of Primus). Everything else stays fp32: normalization runs in fp32 under autocast, and
tensors used outside autocast-cast ops (Primus' position embedding is added to the tokens) would change the result.
So does the final 1x1 output layer of the UNets, which the streaming predictor applies in fp32 (half_precision_keys).

The weights to convert are chosen by layer type, never by tensor shape. Whether the result really is identical is
checked by running the network both ways (outputs_identical), because a custom architecture may use a weight outside
autocast.

On the CPU (fp32, no autocast) the fp16 weights shift predictions slightly, by less than the difference that exists
between GPU and CPU predictions anyway.
"""
from typing import Dict, Optional, Sequence, Set, Tuple

import torch
from torch import nn

from nnunetv2.utilities.helpers import empty_cache

HALF_PRECISION_LAYERS = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d,
                         nn.ConvTranspose3d, nn.Linear)


def half_precision_keys(network: nn.Module, state_dict: Dict[str, torch.Tensor]) -> Set[str]:
    """
    The state dict entries that are the `weight` of a conv, transposed conv or linear layer. Aliases count: many
    dynamic_network_architectures modules are reachable under several names (`...conv` and `...all_modules.0`), and
    every name of such a weight is returned.

    The final 1x1 output layer stays fp32: the streaming predictor (feature ring) applies it itself, in fp32 and
    outside autocast, so a rounded copy would change its results. It is a few kB.
    """
    from nnunetv2.inference.predict_streaming import find_linear_head
    head, _ = find_linear_head(network)
    modules = dict(network.named_modules(remove_duplicate=False))
    keys = set()
    for k, v in state_dict.items():
        if not v.is_floating_point():
            continue
        module_name, _, param_name = k.rpartition('.')
        if head is not None and module_name == head:
            continue
        if param_name == 'weight' and isinstance(modules.get(module_name), HALF_PRECISION_LAYERS):
            keys.add(k)
    return keys


def to_half_precision(state_dict: Dict[str, torch.Tensor], keys: Set[str]) -> Dict[str, torch.Tensor]:
    """
    A copy of state_dict with the tensors under `keys` converted to fp16. Tensors that were aliases of each other
    (same memory) stay aliases, so the checkpoint writer still stores them once.
    """
    converted: Dict[tuple, torch.Tensor] = {}
    result = type(state_dict)()
    if hasattr(state_dict, '_metadata'):
        result._metadata = state_dict._metadata
    for k, v in state_dict.items():
        if k not in keys or v.dtype == torch.float16:
            result[k] = v
            continue
        view = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape), tuple(v.stride()), v.dtype)
        if view not in converted:
            converted[view] = v.detach().half()
        result[k] = converted[view]
    return result


def _forward(network: nn.Module, state_dict: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    network.load_state_dict(state_dict)
    with torch.no_grad(), torch.autocast(x.device.type, enabled=x.device.type == 'cuda'):
        out = network(x)
    if isinstance(out, (list, tuple)):  # deep supervision should be off at inference, but be safe
        out = out[0]
    return out.float()


def outputs_identical(network: nn.Module, reference: Dict[str, torch.Tensor], candidate: Dict[str, torch.Tensor],
                      input_shape: Sequence[int], device: torch.device) -> Tuple[Optional[bool], str]:
    """
    Runs the network on one random input under fp16 autocast with both state dicts and compares the outputs bit for
    bit. Returns (True, ...) if identical, (False, reason) if not, (None, reason) if the check could not run (no GPU,
    out of memory, or the reference itself is not reproducible). The network's weights are left at `reference`.
    """
    if device.type != 'cuda':
        return None, 'no GPU: the check needs fp16 autocast on CUDA'
    old_benchmark, old_deterministic = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    network = network.to(device).eval()
    try:
        generator = torch.Generator(device='cpu').manual_seed(1234)
        x = torch.randn(tuple(input_shape), generator=generator).to(device)
        ref = _forward(network, reference, x)
        ref_again = _forward(network, reference, x)
        if not torch.equal(ref, ref_again):
            return None, 'the network does not give the same output twice for the same input'
        out = _forward(network, candidate, x)
        if torch.equal(ref, out):
            return True, 'bitwise identical'
        return False, f'outputs differ (max abs difference {(ref - out).abs().max().item():.3g})'
    except torch.cuda.OutOfMemoryError:
        return None, 'out of GPU memory'
    finally:
        network.load_state_dict(reference)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = old_benchmark, old_deterministic
        empty_cache(device)


def short_error(e: Exception, limit: int = 300) -> str:
    """The start of an error message (load_state_dict lists every missing key)."""
    text = str(e).strip()
    return text if len(text) <= limit else text[:limit] + ' ...'


def same_outputs(a: nn.Module, b: nn.Module, state_dict: Dict[str, torch.Tensor], input_shape: Sequence[int],
                 device: torch.device) -> Tuple[bool, str]:
    """
    Whether two networks (built by different trainers) compute the same thing: both load `state_dict` strictly and
    give bitwise identical outputs for one random input (deterministic kernels; under fp16 autocast on CUDA, as at
    inference).
    """
    old_benchmark, old_deterministic = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    try:
        x = torch.randn(tuple(input_shape), generator=torch.Generator(device='cpu').manual_seed(1234)).to(device)
        outs = [_forward(n.to(device).eval(), state_dict, x) for n in (a, b)]
        if outs[0].shape != outs[1].shape:
            return False, f'output shapes differ ({tuple(outs[0].shape)} vs {tuple(outs[1].shape)})'
        if torch.equal(*outs):
            return True, 'identical outputs'
        return False, f'outputs differ (max abs difference {(outs[0] - outs[1]).abs().max().item():.3g})'
    except RuntimeError as e:  # e.g. the weights do not load strictly into one of them
        return False, short_error(e)
    finally:
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = old_benchmark, old_deterministic
        empty_cache(device)
