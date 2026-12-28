"""
Channels-last memory format for the U-Nets of nnU-Net.

cuDNN's fast fp16 convolutions work on channels-last tensors. In PyTorch's default format it converts the input and the
output of every convolution, which takes about a fifth of the GPU time of a 3d_fullres training step. On the CPU, oneDNN
converts in the same way. Changing the format of the weights alone does not help: F.instance_norm always returns a
contiguous tensor, so the next convolution converts again. convert_to_channels_last keeps the format through the whole
network instead. The parameters, the state dict and the result stay the same, up to the rounding of the convolutions.
"""
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

# before torch 2.5, fused SGD refuses the gradients of some layers (it compares strides also where the size is 1).
# torch.compiler.is_compiling is new in 2.3
TORCH_SUPPORTS_CHANNELS_LAST = tuple(int(i) for i in torch.__version__.split('.')[:2]) >= (2, 5)


def _channels_last(x: torch.Tensor) -> torch.memory_format:
    return torch.channels_last_3d if x.ndim == 5 else torch.channels_last


class _InstanceNorm(torch.autograd.Function):
    """F.instance_norm with weight and bias, from operations that keep the memory format of the input."""
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        shape = (1, -1) + (1,) * (x.ndim - 2)
        x_float = x.float()
        var, mean = torch.var_mean(x_float, tuple(range(2, x.ndim)), correction=0, keepdim=True)
        inv_std = torch.rsqrt(var + eps)
        ctx.save_for_backward(x, weight, mean, inv_std)
        return ((x_float - mean) * (inv_std * weight.view(shape)) + bias.view(shape)).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, weight, mean, inv_std = ctx.saved_tensors
        axes = tuple(range(2, x.ndim))
        num_voxels = x[0, 0].numel()
        grad_float, centered = grad.float(), x.float() - mean
        sum_grad = grad_float.sum(axes, keepdim=True)
        sum_grad_x = (grad_float * centered).sum(axes, keepdim=True)
        grad_x = (grad_float - sum_grad / num_voxels - centered * (sum_grad_x * inv_std ** 2 / num_voxels)) * \
                 (inv_std * weight.view((1, -1) + (1,) * len(axes)))
        return grad_x.to(grad.dtype), (sum_grad_x * inv_std).sum(0).view(-1), sum_grad.sum(0).view(-1), None


def _instance_norm_of_one_sample(x, weight, bias, eps):
    """
    The instance norm of one sample is the batch norm of a batch of one, which has a fast channels-last kernel on the
    GPU (cuDNN) and on the CPU.
    """
    cudnn = torch.backends.cudnn.enabled
    if x.device.type != 'cpu':
        # not F.batch_norm: it refuses a single voxel, which _instance_norm has checked already
        return torch.batch_norm(x, weight, bias, None, None, True, 0., eps, cudnn)
    # The CPU kernel adds up all voxels one after the other in fp32, which is off by up to 5e-3 on large patches. Take
    # the statistics of slabs from it (momentum 1 writes them into the running statistics) and combine them. This has
    # no gradient with respect to the statistics.
    means, variances, sizes = [], [], []
    for slab in x.split(max(1, 2 ** 14 // x[0, 0, 0].numel()), 2):
        mean, var = x.new_zeros(x.shape[1]), x.new_zeros(x.shape[1])
        torch.batch_norm(slab, None, None, mean, var, True, 1., eps, cudnn)
        size = slab[0, 0].numel()
        means.append(mean)
        variances.append(var * ((size - 1) / size) if size > 1 else torch.zeros_like(var))
        sizes.append(size)
    share = x.new_tensor(sizes)[:, None] / sum(sizes)
    means, variances = torch.stack(means), torch.stack(variances)
    mean = (means * share).sum(0)
    var = ((variances + (means - mean) ** 2) * share).sum(0)
    return torch.batch_norm(x, weight, bias, mean, var, False, 0., eps, cudnn)


def _instance_norm(self, x):
    F._verify_spatial_size(x.shape)  # as F.instance_norm. nnUNetTrainer_PGPS replaces it to allow a single voxel
    if torch.compiler.is_compiling() or (x.device.type == 'cpu' and torch.is_grad_enabled()):
        # Inductor fuses this into two kernels per norm, for any batch size. Without torch.compile it is a dozen kernels
        return _InstanceNorm.apply(x, self.weight, self.bias, self.eps)
    samples = [_instance_norm_of_one_sample(s, self.weight, self.bias, self.eps) for s in x.split(1)]
    return samples[0] if len(samples) == 1 else torch.cat(samples)


class InstanceNorm2dKeepFormat(nn.InstanceNorm2d):
    forward = _instance_norm


class InstanceNorm3dKeepFormat(nn.InstanceNorm3d):
    forward = _instance_norm


def _input_to_channels_last(module, args):
    x = args[0]
    if x.shape[1] == 1:
        # one channel is contiguous in both formats. The strides decide which one PyTorch picks, so set them (a view)
        x = x.reshape(x.shape[0], *x.shape[2:], 1).movedim(-1, 1)
    else:
        x = x.contiguous(memory_format=_channels_last(x))
    return (x, *args[1:])


def _features_to_contiguous(module, args):
    return (args[0].contiguous(), *args[1:])


def _output_to_contiguous(module, args, output):
    # losses and other code outside the network may call .view() on the output
    if isinstance(output, (list, tuple)):
        return type(output)(o.contiguous() for o in output)
    return output.contiguous()


def convert_to_channels_last(network: nn.Module, device: torch.device) -> bool:
    """
    Converts network in place and returns whether it did. Only the U-Nets of dynamic_network_architectures (other
    networks may call .view() on their features), only with torch >= 2.5, and only where it was measured to be faster:
    on GPUs of the Ampere generation or newer and on CPUs with oneDNN.

    Call it before the optimizer is created: fused optimizers need their state in the format of the weights. Compile the
    network with compile_options(network). Inputs and outputs of the network stay contiguous.
    """
    if not TORCH_SUPPORTS_CHANNELS_LAST or is_channels_last(network) or \
            type(network).__module__ != 'dynamic_network_architectures.architectures.unet':
        return False
    if device.type == 'cuda':
        faster = torch.cuda.get_device_capability(device) >= (8, 0)
    else:
        faster = device.type == 'cpu' and torch.backends.mkldnn.is_available()
    if not faster:
        return False
    # a segmentation layer with more outputs than features: converting its input is cheaper than converting its output
    many_classes = [m for m in network.decoder.seg_layers if m.out_channels > m.in_channels]
    for m in many_classes:
        m.register_forward_pre_hook(_features_to_contiguous)
    for m in network.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)) and m not in many_classes:
            # not .contiguous(memory_format=...): it returns the weights of a layer with one input channel unchanged
            m.weight.data = torch.empty_like(m.weight, memory_format=_channels_last(m.weight)).copy_(m.weight.data)
        elif type(m) in (nn.InstanceNorm2d, nn.InstanceNorm3d) and m.affine and not m.track_running_stats:
            m.__class__ = InstanceNorm2dKeepFormat if type(m) is nn.InstanceNorm2d else InstanceNorm3dKeepFormat
    network.register_forward_pre_hook(_input_to_channels_last)
    network.register_forward_hook(_output_to_contiguous)
    network.nnunet_channels_last = True
    return True


def is_channels_last(network: nn.Module) -> bool:
    return getattr(network, 'nnunet_channels_last', False)


def compile_options(network: nn.Module) -> Optional[dict]:
    """
    Inductor has its own channels-last pass. It only converts 2D convolutions, and where it is active (inference graphs)
    it ignores the format that 3D convolutions ask for.
    """
    return {'layout_optimization': False} if is_channels_last(network) else None


def match_optimizer_state_memory_format(optimizer: torch.optim.Optimizer) -> None:
    """
    Gives the state of a loaded checkpoint (momentum_buffer, exp_avg, ...) the strides of its parameters. Checkpoints
    store it contiguous. With different strides, fused optimizers raise an error or silently combine the values of
    different weights.
    """
    for p, state in optimizer.state.items():
        for name, value in state.items():
            if isinstance(value, torch.Tensor) and value.shape == p.shape and value.stride() != p.stride():
                state[name] = torch.empty_like(p, dtype=value.dtype, device=value.device).copy_(value)
