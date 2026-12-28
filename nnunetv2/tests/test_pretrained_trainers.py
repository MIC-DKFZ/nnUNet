import io
import os
import tempfile
import unittest
import warnings
from unittest import mock

import torch
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, save_json

from nnunetv2.experiment_planning import like_nnssl
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.training.nnUNetTrainer.pretraining.dynamicPretrainedTrainer import DynamicPretrainedTrainer
from nnunetv2.utilities.channels_last import convert_to_channels_last
from nnunetv2.utilities.checkpoints import save_checkpoint_file
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

PLAIN_UNET = {
    'network_class_name': 'dynamic_network_architectures.architectures.unet.PlainConvUNet',
    'arch_kwargs': {
        'n_stages': 3, 'features_per_stage': [4, 8, 16], 'conv_op': 'torch.nn.modules.conv.Conv3d',
        'kernel_sizes': [[3, 3, 3]] * 3, 'strides': [[1, 1, 1], [2, 2, 2], [2, 2, 2]], 'n_conv_per_stage': [1, 1, 1],
        'n_conv_per_stage_decoder': [1, 1], 'conv_bias': True,
        'norm_op': 'torch.nn.modules.instancenorm.InstanceNorm3d', 'norm_op_kwargs': {'eps': 1e-05, 'affine': True},
        'dropout_op': None, 'dropout_op_kwargs': None, 'nonlin': 'torch.nn.LeakyReLU', 'nonlin_kwargs': {'inplace': True},
    },
    '_kw_requires_import': ['conv_op', 'norm_op', 'dropout_op', 'nonlin'],
}

RESENC_UNET = {
    'network_class_name': 'dynamic_network_architectures.architectures.unet.ResidualEncoderUNet',
    'arch_kwargs': {
        'n_stages': 3, 'features_per_stage': [4, 8, 16], 'conv_op': 'torch.nn.modules.conv.Conv3d',
        'kernel_sizes': [[3, 3, 3]] * 3, 'strides': [[1, 1, 1], [2, 2, 2], [2, 2, 2]], 'n_blocks_per_stage': [1, 2, 2],
        'n_conv_per_stage_decoder': [1, 1], 'conv_bias': True,
        'norm_op': 'torch.nn.modules.instancenorm.InstanceNorm3d', 'norm_op_kwargs': {'eps': 1e-05, 'affine': True},
        'dropout_op': None, 'dropout_op_kwargs': None, 'nonlin': 'torch.nn.LeakyReLU', 'nonlin_kwargs': {'inplace': True},
    },
    '_kw_requires_import': ['conv_op', 'norm_op', 'dropout_op', 'nonlin'],
}

PRIMUSX = {
    'network_class_name': 'PrimusX',
    'arch_kwargs': {'embed_dim': 96, 'patch_embed_size': [8, 8, 8], 'encoder_eva_depth': 2, 'encoder_eva_numheads': 4,
                    'scale_attn_inner': True, 'init_values': 0.1},
    '_kw_requires_import': [],
}


def _plain_unet(patch_size):
    a = PLAIN_UNET
    return get_network_from_plans(a['network_class_name'], a['arch_kwargs'], a['_kw_requires_import'], 1, 3,
                                  allow_init=True, deep_supervision=False)


def _resenc_unet(patch_size):
    a = RESENC_UNET
    return get_network_from_plans(a['network_class_name'], a['arch_kwargs'], a['_kw_requires_import'], 1, 3,
                                  allow_init=True, deep_supervision=False)


def _primusx(patch_size):
    from dynamic_network_architectures.architectures.primus import Primus
    k = PRIMUSX['arch_kwargs']
    return Primus(1, k['embed_dim'], k['patch_embed_size'], 3, k['encoder_eva_depth'], k['encoder_eva_numheads'],
                  patch_size, drop_path_rate=0.2, scale_attn_inner=k['scale_attn_inner'], init_values=k['init_values'])


class TestPretrainedTrainersAtInference(unittest.TestCase):
    """
    nnUNetv2_predict rebuilds the network through the trainer's build_network_architecture. The finetuning trainers
    must build the same network there as during training, including the patch size Primus needs.
    """

    def check(self, trainer_name: str, architecture: dict, patch_size, build_reference):
        torch.manual_seed(0)
        reference = build_reference(patch_size)
        with tempfile.TemporaryDirectory() as model:
            plans = {'plans_name': 'ptPlans', 'configurations': {'3d_fullres': {
                'patch_size': patch_size, 'architecture': architecture}}}
            save_json(plans, join(model, 'plans.json'))
            save_json({'channel_names': {'0': 'CT'}, 'labels': {'background': 0, 'a': 1, 'b': 2},
                       'file_ending': '.nii.gz'}, join(model, 'dataset.json'))
            maybe_mkdir_p(join(model, 'fold_0'))
            save_checkpoint_file({'network_weights': reference.state_dict(), 'trainer_name': trainer_name,
                                  'init_args': {'configuration': '3d_fullres'},
                                  'inference_allowed_mirroring_axes': (0, 1, 2)},
                                 join(model, 'fold_0', 'checkpoint_final.safetensors'))

            predictor = nnUNetPredictor(device=torch.device('cpu'), perform_everything_on_device=False)
            with mock.patch.dict(os.environ, {'nnUNet_compile': 'f'}), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                predictor.initialize_from_trained_model_folder(model, use_folds=(0,))
        self.assertFalse([w for w in caught if 'old build_network_architecture signature' in str(w.message)])

        x = torch.rand(1, 1, *patch_size)
        convert_to_channels_last(reference, predictor.device)  # as the predictor does, for bit-identical outputs
        reference.eval()
        predictor.network.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(reference(x), predictor.network(x)))

    def test_pretrained_trainer(self):
        self.check('PretrainedTrainer', PLAIN_UNET, [16, 32, 32], _plain_unet)

    def test_dynamic_pretrained_trainer(self):
        self.check('DynamicPretrainedTrainer', PLAIN_UNET, [16, 32, 32], _plain_unet)

    def test_primusx_trainer(self):
        self.check('PretrainedTrainer_Primusx', PRIMUSX, [32, 48, 32], _primusx)


class TestPretrainedTrainersInitialize(unittest.TestCase):
    """The pretrained trainers are set up by nnUNetTrainer.initialize and load their weights in _on_network_built, before
    the optimizer is created."""

    def initialized(self, trainer_name, architecture, patch_size, build_reference, use_pretrained_weights=True):
        """(trainer after initialize(), network whose weights are in the checkpoint)"""
        from nnunetv2.training.nnUNetTrainer import nnUNetTrainer as trainer_module
        from nnunetv2.training.nnUNetTrainer.pretraining import dynamicPretrainedTrainer, pretrainedTrainer, \
            thrp_primusx_finetuning
        cls = next(getattr(m, trainer_name) for m in (dynamicPretrainedTrainer, pretrainedTrainer,
                                                      thrp_primusx_finetuning) if hasattr(m, trainer_name))
        torch.manual_seed(0)
        pretrained = build_reference(patch_size)
        with tempfile.TemporaryDirectory() as tmp:
            pre, res, ckpt = join(tmp, 'preprocessed'), join(tmp, 'results'), join(tmp, 'checkpoint.pth')
            data_folder = join(pre, 'Dataset987_Pretrained', 'data')
            maybe_mkdir_p(data_folder)
            open(join(data_folder, 'case_0.b2nd'), 'w').close()  # tells the dataset class
            info = {'checkpoint_path': ckpt, 'pt_num_in_channels': 1, 'pt_used_patchsize': patch_size,
                    'key_to_encoder': pretrained.key_to_encoder, 'key_to_stem': pretrained.key_to_stem,
                    'keys_to_in_proj': list(pretrained.keys_to_in_proj),
                    'key_to_lpe': getattr(pretrained, 'key_to_lpe', None)}
            torch.save({'network_weights': pretrained.state_dict(), 'nnssl_adaptation_plan': {
                'key_to_encoder': info['key_to_encoder'], 'key_to_stem': info['key_to_stem'],
                'keys_to_in_proj': info['keys_to_in_proj'], 'key_to_lpe': info['key_to_lpe'],
                'pretrain_patch_size': list(patch_size),
                'architecture_kwargs': {'n_stages': 3, 'kernel_sizes': [[3, 3, 3]] * 3}}}, ckpt)
            plans = {'dataset_name': 'Dataset987_Pretrained', 'plans_name': 'ptPlans', 'pretrain_info': info,
                     'continue_training': False, 'foreground_intensity_properties_per_channel': {},
                     'configurations': {'3d_fullres': {
                         'data_identifier': 'data', 'patch_size': patch_size, 'batch_size': 2, 'batch_dice': False,
                         'spacing': [1., 1., 1.], 'normalization_schemes': ['ZScoreNormalization'],
                         'architecture': architecture}}}
            dataset_json = {'channel_names': {'0': 'CT'}, 'labels': {'background': 0, 'a': 1, 'b': 2},
                            'file_ending': '.nii.gz'}
            with mock.patch.dict(os.environ, {'nnUNet_preprocessed': pre, 'nnUNet_results': res,
                                              'nnUNet_compile': 'f'}), \
                    mock.patch('sys.stdout', new_callable=io.StringIO):
                trainer = cls(plans, '3d_fullres', 0, dataset_json, device=torch.device('cpu'))
                trainer.use_pretrained_weights = use_pretrained_weights
                torch.manual_seed(1)
                trainer.initialize()
        self.assertIs(cls.initialize, trainer_module.nnUNetTrainer.initialize)
        return trainer, pretrained

    def check(self, *args):
        trainer, pretrained = self.initialized(*args)
        self.assertTrue(trainer.was_initialized)
        encoder = [k for k in pretrained.state_dict() if k.startswith(pretrained.key_to_encoder + '.')]
        self.assertTrue(encoder)
        own = trainer.network.state_dict()
        for k in encoder:
            self.assertTrue(torch.equal(own[k], pretrained.state_dict()[k]), k)
        optimized = [p for g in trainer.optimizer.param_groups for p in g['params']]
        self.assertEqual([id(p) for p in optimized], [id(p) for p in trainer.network.parameters()])

        trainer, pretrained = self.initialized(*args, use_pretrained_weights=False)
        own = trainer.network.state_dict()
        self.assertFalse(all(torch.equal(own[k], pretrained.state_dict()[k]) for k in encoder))

    def test_pretrained_trainer(self):
        self.check('PretrainedTrainer', RESENC_UNET, [16, 32, 32], _resenc_unet)

    def test_dynamic_pretrained_trainer(self):
        self.check('DynamicPretrainedTrainer', RESENC_UNET, [16, 32, 32], _resenc_unet)

    def test_primusx_trainer(self):
        self.check('PretrainedTrainer_Primusx', PRIMUSX, [32, 48, 32], _primusx)

    def test_order(self):
        # custom trainers rely on it: _on_network_built, then the optimizer, then torch.compile
        from nnunetv2.training.nnUNetTrainer.pretraining.pretrainedTrainer import PretrainedTrainer
        calls = []

        def record(name, function):
            def wrapper(*args, **kwargs):
                calls.append(name)
                return function(*args, **kwargs)
            return wrapper

        with mock.patch.object(PretrainedTrainer, '_on_network_built',
                               record('hook', PretrainedTrainer._on_network_built)), \
                mock.patch.object(PretrainedTrainer, 'configure_optimizers',
                                  record('optimizer', PretrainedTrainer.configure_optimizers)), \
                mock.patch.object(PretrainedTrainer, '_do_i_compile', lambda trainer: True), \
                mock.patch('torch.compile', record('compile', lambda module, *args, **kwargs: module)):
            self.initialized('PretrainedTrainer', RESENC_UNET, [16, 32, 32], _resenc_unet)
        self.assertEqual(calls[:3], ['hook', 'optimizer', 'compile'])  # the loss may be compiled as well
        self.assertEqual(calls.count('hook'), 1)


class TestDynamicPretrainedWeightLoading(unittest.TestCase):
    """
    DynamicPretrainedTrainer matches the checkpoint's encoder weights to the network by parameter name and skips
    everything else. A checkpoint of another architecture (a ResEnc checkpoint with the PlainConvUNet of nnUNetPlans)
    used to load nothing at all, silently, and finetuning ran from random weights (GitHub issue #3085).
    """

    @staticmethod
    def load(pretrained, target, patch_size=(16, 32, 32)):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = join(tmp, 'checkpoint.pth')
            plan = {'key_to_encoder': pretrained.key_to_encoder, 'key_to_stem': pretrained.key_to_stem,
                    'keys_to_in_proj': list(pretrained.keys_to_in_proj), 'key_to_lpe': None,
                    'pretrain_patch_size': list(patch_size),
                    'architecture_kwargs': {'n_stages': 3, 'kernel_sizes': [[3, 3, 3]] * 3}}
            torch.save({'network_weights': pretrained.state_dict(), 'nnssl_adaptation_plan': plan}, ckpt)
            with mock.patch('sys.stdout', new_callable=io.StringIO) as stdout:
                DynamicPretrainedTrainer.load_pretrained_weights_dynamic(
                    target, ckpt, 1, 1, list(patch_size), list(patch_size), plan['key_to_encoder'],
                    plan['key_to_stem'], tuple(plan['keys_to_in_proj']), None, [[3, 3, 3]] * 3, 3)
        return stdout.getvalue()

    def test_resenc_checkpoint_into_plainconv_raises(self):
        torch.manual_seed(0)
        with self.assertRaisesRegex(RuntimeError, 'None of the pretrained encoder weights fit'):
            self.load(_resenc_unet(None), _plain_unet(None))

    def test_resenc_checkpoint_into_resenc_loads_everything(self):
        torch.manual_seed(0)
        pretrained = _resenc_unet(None)
        torch.manual_seed(1)
        target = _resenc_unet(None)
        output = self.load(pretrained, target)
        self.assertIn('100.0 %', output)
        target_encoder = dict(target.encoder.named_parameters())
        for name, p in pretrained.encoder.named_parameters():
            self.assertTrue(torch.equal(p, target_encoder[name]), name)


class TestPlanLikeDynamicArchitectureCheck(unittest.TestCase):
    RESENC = 'dynamic_network_architectures.architectures.unet.ResidualEncoderUNet'
    PLAIN = 'dynamic_network_architectures.architectures.unet.PlainConvUNet'

    def test_matching_and_unknown_architectures_pass(self):
        for pt, base in [('ResEncL', self.RESENC), ('NoSkipResEncL', self.RESENC), ('ResidualEncoderUNet', self.RESENC),
                         (self.RESENC, self.RESENC), ('PlainConvUNet', self.PLAIN), (None, self.PLAIN),
                         ('SomethingNew', self.PLAIN), ('ResEncL', 'my_package.MyUNet')]:
            like_nnssl.check_base_plan_matches_checkpoint(base, pt, 'somePlans')

    def test_other_architecture_family_raises(self):
        for pt, base in [('ResEncL', self.PLAIN), ('ResidualEncoderUNet', self.PLAIN), ('PlainConvUNet', self.RESENC),
                         ('PrimusM', self.RESENC)]:
            with self.assertRaisesRegex(ValueError, 'does not match the architecture of the base plan'):
                like_nnssl.check_base_plan_matches_checkpoint(base, pt, 'somePlans')

    def test_plan_like_dynamic_refuses_before_writing_anything(self):
        dataset_name = 'Dataset987_ArchCheck'
        with tempfile.TemporaryDirectory() as tmp:
            maybe_mkdir_p(join(tmp, dataset_name))
            save_json({'plans_name': 'nnUNetPlans', 'configurations': {'3d_fullres': {
                'patch_size': [16, 32, 32], 'architecture': PLAIN_UNET}}}, join(tmp, dataset_name, 'nnUNetPlans.json'))
            ckpt = join(tmp, 'checkpoint.pth')
            torch.save({'nnssl_adaptation_plan': {'architecture_plans': {'arch_class_name': 'ResEncL'}}}, ckpt)
            with mock.patch.object(like_nnssl, 'nnUNet_preprocessed', tmp), \
                    mock.patch.object(like_nnssl, 'convert_id_to_dataset_name', return_value=dataset_name):
                with self.assertRaisesRegex(ValueError, 'does not match the architecture of the base plan'):
                    like_nnssl.plan_like_dynamic(987, 'test', ckpt, 'nnUNetPlans')
            self.assertEqual(os.listdir(join(tmp, dataset_name)), ['nnUNetPlans.json'])


if __name__ == '__main__':
    unittest.main()
