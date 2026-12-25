import copy
import unittest
from unittest import mock

import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet, ResidualEncoderUNet
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.patch_size.nnUNetTrainer_PGPS import single_voxel_instance_norm
from nnunetv2.utilities.channels_last import InstanceNorm3dKeepFormat, TORCH_SUPPORTS_CHANNELS_LAST, _InstanceNorm, \
    _instance_norm_of_one_sample, compile_options, convert_to_channels_last, is_channels_last, \
    match_optimizer_state_memory_format

CUDA = torch.device('cuda')


def build(cls=PlainConvUNet, dim=3, input_channels=1, num_classes=3):
    conv, norm = (nn.Conv3d, nn.InstanceNorm3d) if dim == 3 else (nn.Conv2d, nn.InstanceNorm2d)
    first_kernel, first_stride = ((1, 3, 3), (1, 2, 2)) if dim == 3 else (3, 2)
    blocks = {'n_conv_per_stage' if cls is PlainConvUNet else 'n_blocks_per_stage': 2}
    # SiLU instead of LeakyReLU: the kink of LeakyReLU turns rounding differences around 0 into gradient differences
    return cls(input_channels=input_channels, n_stages=3, features_per_stage=(8, 16, 32), conv_op=conv,
               kernel_sizes=(first_kernel, 3, 3), strides=(1, first_stride, 2), num_classes=num_classes,
               n_conv_per_stage_decoder=1, conv_bias=True, norm_op=norm,
               norm_op_kwargs={'eps': 1e-5, 'affine': True}, nonlin=nn.SiLU, deep_supervision=True, **blocks)


def convert(network, capability=(8, 6)):
    with mock.patch('torch.cuda.get_device_capability', lambda device: capability):
        return convert_to_channels_last(network, CUDA)


def forward_backward(network, x):
    output = network(x)
    generator = torch.Generator().manual_seed(1)
    sum((o * torch.randn(o.shape, generator=generator)).sum() for o in output).backward()
    return output, [p.grad for p in network.parameters()]


@unittest.skipUnless(TORCH_SUPPORTS_CHANNELS_LAST, 'networks are only converted with torch >= 2.5')
class TestChannelsLast(unittest.TestCase):
    def test_same_output_and_gradients(self):
        torch.manual_seed(0)
        # the third has more classes than features in its output layers
        for kwargs in ({}, {'input_channels': 4}, {'num_classes': 40}, {'dim': 2}, {'cls': ResidualEncoderUNet},
                       {'cls': ResidualEncoderUNet, 'dim': 2, 'input_channels': 2}):
            with self.subTest(**kwargs):
                network = build(**kwargs)
                converted = copy.deepcopy(network)
                self.assertTrue(convert(converted))
                size = (4, 16, 16) if kwargs.get('dim', 3) == 3 else (32, 32)
                x = torch.randn((2, kwargs.get('input_channels', 1), *size))
                output, grads = forward_backward(network, x)
                output_converted, grads_converted = forward_backward(converted, x)
                for a, b in zip(output, output_converted):
                    self.assertTrue(b.is_contiguous())
                    torch.testing.assert_close(b, a, rtol=0, atol=1e-4)
                largest = max(float(g.abs().max()) for g in grads)
                for a, b in zip(grads, grads_converted):
                    torch.testing.assert_close(b, a, rtol=0, atol=1e-4 * largest)

    def test_features_stay_channels_last(self):
        # one contiguous tensor on the way and every convolution after it converts again
        for dim, memory_format in ((2, torch.channels_last), (3, torch.channels_last_3d)):
            with self.subTest(dim=dim):
                x = torch.randn((2, 1, *(4, 16, 16)[-dim:]))
                conv = (nn.Conv2d if dim == 2 else nn.Conv3d)(8, 8, 3).to(memory_format=memory_format)
                features = x.expand(2, 8, *x.shape[2:]).contiguous(memory_format=memory_format)
                if not conv(features).is_contiguous(memory_format=memory_format):
                    self.skipTest('PyTorch has no channels-last kernel for these convolutions here')  # 3D on Macs
                network = build(dim=dim)
                convert(network)
                formats = []
                for m in network.modules():
                    # PyTorch computes 1x1 convolutions without oneDNN if there is only one thread
                    if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)) \
                            and max(m.kernel_size) > 1:
                        m.register_forward_hook(lambda module, args, output: formats.append(
                            args[0].is_contiguous(memory_format=memory_format)
                            and output.is_contiguous(memory_format=memory_format)))
                network(x)
                self.assertGreater(len(formats), 0)
                self.assertTrue(all(formats))

    def test_same_prediction(self):
        torch.manual_seed(0)
        for kwargs, size in (({}, (32, 64, 64)), ({'dim': 2, 'input_channels': 3}, (320, 256))):
            with self.subTest(**kwargs), torch.inference_mode():
                network = build(**kwargs)
                converted = copy.deepcopy(network)
                convert(converted)
                x = torch.randn((1, kwargs.get('input_channels', 1), *size))
                torch.testing.assert_close(converted(x)[0], network(x)[0], rtol=0, atol=1e-4)

    def test_instance_norm_of_one_sample(self):
        # large enough for several slabs. The batch norm kernel alone is off by up to 1e-3 here
        torch.manual_seed(0)
        for shape in ((1, 5, 40, 64, 64), (1, 5, 600, 512), (1, 5, 3, 2, 2)):
            x = torch.randn(shape) * 3 + 2
            weight, bias = torch.rand(5) + 0.5, torch.randn(5)
            expected = nn.functional.instance_norm(x.double(), None, None, weight.double(), bias.double())
            x = x.contiguous(memory_format=torch.channels_last_3d if len(shape) == 5 else torch.channels_last)
            actual = _instance_norm_of_one_sample(x, weight, bias, 1e-5)
            torch.testing.assert_close(actual.double(), expected, rtol=0, atol=3e-5)

    def test_single_voxel(self):
        # refused as by nn.InstanceNorm3d, unless nnUNetTrainer_PGPS allows it
        norm = InstanceNorm3dKeepFormat(4, affine=True)
        nn.init.normal_(norm.bias)
        x = torch.randn(2, 4, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, 'more than 1 spatial element'):
            norm(x)
        with single_voxel_instance_norm(True):
            for grad in (True, False):
                with torch.set_grad_enabled(grad):
                    torch.testing.assert_close(norm(x), norm.bias.view(1, 4, 1, 1, 1).expand_as(x), rtol=0,
                                               atol=1e-3)

    def test_instance_norm_function(self):
        # the variant with a gradient
        torch.manual_seed(0)
        for shape in ((2, 5, 4, 6, 8), (3, 5, 16, 8)):
            norm = (nn.InstanceNorm3d if len(shape) == 5 else nn.InstanceNorm2d)(5, eps=1e-5, affine=True)
            with torch.no_grad():
                norm.weight.uniform_(0.5, 2)
                norm.bias.normal_()
            x = (torch.randn(shape) * 3 + 1).requires_grad_()
            grad = torch.randn(shape)
            inputs = (x, norm.weight, norm.bias)
            expected = norm(x)
            actual = _InstanceNorm.apply(*inputs, norm.eps)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
            for a, b in zip(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)

    def test_state_dict_is_exchangeable(self):
        network, converted = build(), build()
        convert(converted)
        self.assertEqual(list(network.state_dict()), list(converted.state_dict()))
        converted.load_state_dict(network.state_dict())
        for a, b in zip(network.parameters(), converted.parameters()):
            self.assertTrue(torch.equal(a, b))
        x = torch.randn(1, 1, 4, 16, 16)
        torch.testing.assert_close(converted(x)[0], network(x)[0], rtol=0, atol=1e-4)

    def test_optimizer_state_of_a_loaded_checkpoint(self):
        # fused optimizers can silently combine the values of different weights if the strides differ
        x = torch.randn((2, 1, 4, 16, 16), dtype=torch.float64)
        for cls, kwargs in ((torch.optim.SGD, {'momentum': 0.99}), (torch.optim.AdamW, {'amsgrad': True})):
            with self.subTest(optimizer=cls.__name__):
                network = build().double()
                optimizer = cls(network.parameters(), 0.01, fused=True, **kwargs)
                forward_backward(network, x)
                optimizer.step()
                converted = copy.deepcopy(network)
                convert(converted)
                optimizer_converted = cls(converted.parameters(), 0.01, fused=True, **kwargs)
                optimizer_converted.load_state_dict(copy.deepcopy(optimizer.state_dict()))
                match_optimizer_state_memory_format(optimizer_converted)
                for p, state in optimizer_converted.state.items():
                    for value in state.values():
                        if value.shape == p.shape:
                            self.assertEqual(value.stride(), p.stride())
                for n, o in ((network, optimizer), (converted, optimizer_converted)):
                    o.zero_grad()
                    forward_backward(n, x)
                    o.step()
                for a, b in zip(converted.parameters(), network.parameters()):
                    # not the biases: a bias before an instance norm has no gradient, and AdamW amplifies the noise
                    if a.ndim > 2:
                        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)

    def test_what_is_not_converted(self):
        class CustomUNet(PlainConvUNet):
            pass

        custom = build()
        custom.__class__ = CustomUNet
        self.assertFalse(convert(custom))  # may do anything with its features
        self.assertFalse(convert(build(), capability=(7, 5)))
        network = build()
        self.assertFalse(convert_to_channels_last(network, torch.device('mps')))
        with mock.patch('torch.backends.mkldnn.is_available', lambda: False):
            self.assertFalse(convert_to_channels_last(network, torch.device('cpu')))
        with mock.patch('nnunetv2.utilities.channels_last.TORCH_SUPPORTS_CHANNELS_LAST', False):
            self.assertFalse(convert(network))
        self.assertFalse(is_channels_last(network))
        self.assertIsNone(compile_options(network))
        self.assertTrue(convert(network))
        self.assertFalse(convert(network))  # only once
        self.assertEqual(compile_options(network), {'layout_optimization': False})


if __name__ == '__main__':
    unittest.main()
