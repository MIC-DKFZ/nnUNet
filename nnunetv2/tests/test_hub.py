import math
import os
import tempfile

import pytest
import torch
import yaml
from torch import nn

from nnunetv2.hub import metadata as md
from nnunetv2.hub.results import pool_summaries, ranking_dice, strip_paths
from nnunetv2.hub.weights import half_precision_keys, outputs_identical, same_outputs, to_half_precision
from nnunetv2.utilities.checkpoints import load_network_weights, save_checkpoint_file


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(2, 4, 3)
        self.norm = nn.InstanceNorm3d(4, affine=True)
        self.all_modules = nn.Sequential(self.conv, self.norm)  # alias, like dynamic_network_architectures


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()
        self.proj = nn.Linear(4, 8)
        self.pos_embed = nn.Parameter(torch.randn(1, 5, 8))  # 3D, but must stay fp32 (used outside autocast)


def test_half_precision_keys_by_layer_type():
    net = _Net()
    keys = half_precision_keys(net, net.state_dict())
    assert keys == {'block.conv.weight', 'block.all_modules.0.weight', 'proj.weight'}
    assert 'pos_embed' not in keys  # chosen by layer type, not by shape


def test_to_half_precision_keeps_aliases_and_halves_file():
    net = _Net()
    sd = net.state_dict()
    keys = half_precision_keys(net, sd)
    half = to_half_precision(sd, keys)
    assert half['block.conv.weight'] is half['block.all_modules.0.weight']
    assert half['block.conv.weight'].dtype == torch.float16 and half['block.conv.bias'].dtype == torch.float32
    assert torch.equal(half['block.conv.weight'], sd['block.conv.weight'].half())
    with tempfile.TemporaryDirectory() as d:
        f32, f16 = os.path.join(d, 'a.safetensors'), os.path.join(d, 'b.safetensors')
        save_checkpoint_file({'network_weights': sd}, f32)
        save_checkpoint_file({'network_weights': half}, f16)
        loaded = load_network_weights(f16)
        assert loaded['block.conv.weight'].dtype == torch.float16
        net.load_state_dict(loaded)  # fp16 tensors load into the fp32 parameters
        # the conv weight is stored once despite its two names: the fp16 file is smaller by its half size
        conv_bytes = sd['block.conv.weight'].numel() * 2
        lin_bytes = sd['proj.weight'].numel() * 2
        assert os.path.getsize(f32) - os.path.getsize(f16) >= conv_bytes + lin_bytes - 64


def test_outputs_identical_needs_cuda():
    net = nn.Conv3d(1, 1, 3)
    ok, reason = outputs_identical(net, net.state_dict(), net.state_dict(), (1, 1, 8, 8, 8), torch.device('cpu'))
    assert ok is None and 'GPU' in reason


def _case(name, dice_1, dice_2):
    m = lambda d: {'Dice': d, 'IoU': d, 'n_ref': 0 if (d is None or (isinstance(d, float) and math.isnan(d))) else 1}
    return {'prediction_file': f'/abs/path/{name}.nii.gz', 'reference_file': f'/other/{name}.nii.gz',
            'metrics': {'1': m(dice_1), '2': m(dice_2)}}


def test_pool_summaries_and_ranking():
    s1 = {'metric_per_case': [_case('a', 0.8, float('nan')), _case('b', 0.6, float('nan'))]}
    s2 = {'metric_per_case': [_case('c', 1.0, float('nan'))]}
    pooled = pool_summaries([s1, s2])
    assert pooled['mean']['1']['Dice'] == pytest.approx(0.8)
    assert math.isnan(pooled['mean']['2']['Dice'])  # label 2 never occurs
    assert math.isnan(pooled['foreground_mean']['Dice'])  # nnU-Net's mean is NaN then ...
    assert ranking_dice(pooled) == pytest.approx(0.8)  # ... the ranking metric skips the label
    stripped = strip_paths(pooled)
    assert stripped['metric_per_case'][0]['prediction_file'] == 'a.nii.gz'
    # a label in no reference case is skipped even when a model predicts it somewhere (its Dice there is 0)
    s3 = {'metric_per_case': [_case('d', 0.6, float('nan')), _case('e', 0.8, 0.0)]}
    s3['metric_per_case'][1]['metrics']['2']['n_ref'] = 0
    pooled = pool_summaries([s3])
    assert pooled['mean']['2']['Dice'] == 0 and ranking_dice(pooled) == pytest.approx(0.7)


class _Head(nn.Module):
    def __init__(self, relu=False):
        super().__init__()
        self.proj, self.relu = nn.Linear(4, 8), relu

    def forward(self, x):
        return torch.relu(self.proj(x)) if self.relu else self.proj(x)


def test_same_outputs():
    cpu = torch.device('cpu')
    weights = {k: v.clone() for k, v in _Head().state_dict().items()}
    assert same_outputs(_Head(), _Head(), weights, (2, 4), cpu) == (True, 'identical outputs')
    assert not same_outputs(_Head(), _Head(relu=True), weights, (2, 4), cpu)[0]  # same weights, other network
    same, reason = same_outputs(_Head(), nn.Sequential(nn.Linear(4, 8)), weights, (2, 4), cpu)
    assert not same and 'state_dict' in reason  # the weights do not even load strictly


@pytest.mark.parametrize('data_license, per_source, expected', [
    ('CC-BY-SA-4.0', False, 'CC-BY-SA-4.0'),
    ('CC-BY-NC-ND-4.0', False, 'CC-BY-NC-4.0'),  # ND restricts the data, not models
    ('cc-by-nc-sa-4.0', False, 'CC-BY-NC-SA-4.0'),
    ('CC-BY-3.0', False, 'CC-BY-3.0'),
    ('CC-BY-SA-4.0', True, None),  # several sources: decided by hand
    ('PROMISE12 data terms', False, None),
])
def test_weights_license_default(data_license, per_source, expected):
    assert md.weights_license_default(data_license, per_source) == expected


def test_templates_and_validation():
    dataset_json = {'labels': {'background': 0, 'PZ': 1, 'transition_zone': 2, 'ignore': 3},
                    'license': 'CC-BY-SA-4.0', 'description': 'prostate MRI', 'reference': ['https://x.org'],
                    'name': 'Prostate', 'file_ending': '.nii.gz', 'channel_names': {'0': 'T2', '1': 'ADC'}}
    meta = yaml.safe_load(md.dataset_template('Dataset005_Prostate', dataset_json, None))
    assert meta['labels'] == {'PZ': 'TODO', 'transition_zone': 'transition zone'}  # ignore label left out
    assert meta['imaging_modality'] == {'0': 'TODO', '1': 'TODO'}  # not guessed from the channel names
    problems = md.validate_dataset_meta(meta, 'Dataset005_Prostate', dataset_json)
    assert any('labels.PZ' in p for p in problems) and any('data_changes' in p for p in problems)
    assert any('imaging_modality.0' in p for p in problems)
    meta['labels']['PZ'] = 'peripheral zone'
    meta['data_changes'] = 'none'
    meta['imaging_modality'] = {'0': 'MRI', '1': 'MRI'}
    assert md.validate_dataset_meta(meta, 'Dataset005_Prostate', dataset_json) == []
    for bad in ({'0': 'T2', '1': 'MRI'}, {'0': 'MRI'}, {'0': 'MRI', '1': []}, None):
        meta['imaging_modality'] = bad
        assert any('imaging_modality' in p for p in md.validate_dataset_meta(meta, 'Dataset005_Prostate', dataset_json))
    # pre-filled from the raw dataset.json's imaging_modality (a list where the modality varies per case)
    raw = dict(dataset_json, imaging_modality={'0': ['CT', 'MRI'], '1': 'MRI'})
    meta = yaml.safe_load(md.dataset_template('Dataset005_Prostate', dataset_json, raw))
    assert meta['imaging_modality'] == {'0': ['CT', 'MRI'], '1': 'MRI'}
    raw['imaging_modality'] = {'0': 'MRI T2w (free text)', '1': 'MRI'}  # not the vocabulary: asked, not copied
    assert yaml.safe_load(md.dataset_template('Dataset005_Prostate', dataset_json, raw))['imaging_modality'] == \
        {'0': 'TODO', '1': 'TODO'}

    hub = yaml.safe_load(md.hub_template('Dataset005_Prostate', 'CC-BY-SA-4.0', False, ['tr__nnUNetPlans__3d_fullres']))
    assert hub['weights_license'] == 'CC-BY-SA-4.0'
    assert md.validate_hub_meta(hub, 'Dataset005_Prostate', ['tr__nnUNetPlans__3d_fullres']) == []
    hub['recommended_variant'] = 'nope'
    assert md.validate_hub_meta(hub, 'Dataset005_Prostate', ['tr__nnUNetPlans__3d_fullres'])
    hub['recommended_variant'] = None
    hub['inference_trainer'] = {'tr': 'nnUNetTrainer'}
    assert md.validate_hub_meta(hub, 'Dataset005_Prostate', ['tr__nnUNetPlans__3d_fullres']) == []
    hub['inference_trainer'] = {'other': 'nnUNetTrainer'}  # no variant was trained with it
    assert md.validate_hub_meta(hub, 'Dataset005_Prostate', ['tr__nnUNetPlans__3d_fullres'])
    hub['inference_trainer'] = ['nnUNetTrainer']
    assert md.validate_hub_meta(hub, 'Dataset005_Prostate', ['tr__nnUNetPlans__3d_fullres'])
    # custom plans need a note: the template asks for it, validation insists
    custom = ['tr__nnUNetPlans__3d_fullres', 'tr__myPlans__3d_fullres']
    hub = yaml.safe_load(md.hub_template('Dataset005_Prostate', 'CC-BY-SA-4.0', False, custom))
    assert hub['variant_notes'] == {'tr__myPlans__3d_fullres': 'TODO'}
    hub['variant_notes'] = {}
    assert any('variant_notes needs a note for tr__myPlans__3d_fullres' in p
               for p in md.validate_hub_meta(hub, 'Dataset005_Prostate', custom))
    hub['variant_notes'] = {'tr__myPlans__3d_fullres': 'ResEnc L with a larger patch'}
    assert md.validate_hub_meta(hub, 'Dataset005_Prostate', custom) == []
    hub['variant_notes']['nope__x__3d_fullres'] = 'x'
    assert md.validate_hub_meta(hub, 'Dataset005_Prostate', custom)


# ---- client: names, variants, inputs -------------------------------------------------------------------------------
from nnunetv2.hub import client
from nnunetv2.hub.client import (HubError, check_network_classes, check_outputs, check_trainer, match_variant,
                                 plan_cases, resolve)


def _index():
    def model(repo, ds, nnunet_ds, dice,
              variants=('tr__nnUNetPlans__3d_fullres', 'tr__nnUNetResEncUNetLPlans__3d_fullres')):
        return {'repo_id': repo, 'revision': 'r' * 40, 'dataset': ds, 'nnunet_dataset': nnunet_ds, 'cv_dice': dice,
                'tier': 'official' if repo.startswith('MIC-DKFZ/') else 'community', 'best_variant': variants[0],
                'default_variant': variants[-1], 'variants': {v: {'trainer': 'tr'} for v in variants},
                'needs_external_trainer': False, 'nnunet_version': '2.9'}
    # datasets are keyed by short name; the nnU-Net dataset names are the uploaders' own
    models = [model('MIC-DKFZ/a', 'msd-hippocampus', 'Dataset004_Hippocampus', 0.88),
              model('MIC-DKFZ/b', 'liver', 'Dataset500_Liver', 0.9),
              model('MIC-DKFZ/e', 'kidney', 'Dataset500_Kidney', 0.8),
              model('someone/c', 'spleen-x', 'Dataset777_Spleen', 0.95),
              model('someone/d', 'msd-hippocampus', 'Dataset123_MyHippocampus', 0.89)]
    datasets = {'msd-hippocampus': {'short_name': 'msd-hippocampus', 'models': ['someone/d', 'MIC-DKFZ/a']},
                'liver': {'short_name': 'liver', 'models': ['MIC-DKFZ/b']},
                'kidney': {'short_name': 'kidney', 'models': ['MIC-DKFZ/e']},
                'spleen-x': {'short_name': 'spleen-x', 'models': ['someone/c']}}
    for d in datasets.values():
        d['source'] = {'name': d['short_name'].upper()}
    return {'models': models, 'datasets': datasets}


def test_resolve_names():
    index = _index()
    assert resolve(index, 'msd-hippocampus')[0]['repo_id'] == 'someone/d'  # best model of the dataset
    # official models also answer to the nnU-Net name and number they were trained as
    assert resolve(index, 'Dataset004_Hippocampus')[0]['repo_id'] == 'someone/d'
    assert resolve(index, '4')[0]['repo_id'] == 'someone/d'
    assert resolve(index, 'dataset004')[0]['repo_id'] == 'someone/d'
    record, variant = resolve(index, 'MIC-DKFZ/a')  # a repo runs its recommended (default) variant
    assert record['repo_id'] == 'MIC-DKFZ/a' and variant == 'tr__nnUNetResEncUNetLPlans__3d_fullres'
    assert resolve(index, 'msd-hippocampus')[1] == 'tr__nnUNetPlans__3d_fullres'  # a dataset: best variant
    with pytest.raises(HubError, match='ambiguous') as e:
        resolve(index, '500')  # two official datasets share the number: list them
    assert 'liver' in str(e.value) and 'kidney' in str(e.value)
    assert 'Dataset500_Liver' in str(e.value)  # with the nnU-Net dataset names
    for name in ('777', 'Dataset123_MyHippocampus', 'pancreas'):  # community names and numbers are not looked up
        with pytest.raises(HubError, match='No dataset or model'):
            resolve(index, name)


def test_resolve_revision(monkeypatch):
    # an earlier commit: its own variants and defaults, not today's
    old = {'dataset': 'Dataset004_Hippocampus', 'best_variant': 'old__p__3d_fullres',
           'default_variant': 'old__p__3d_fullres', 'nnunet_version': '2.8',
           'variants': {'old__p__3d_fullres': {'trainer': 'old', 'has_fold_all': False}}}
    monkeypatch.setattr(client, '_model_info', lambda repo, rev: old)
    record, variant = resolve(_index(), 'MIC-DKFZ/a', revision='0123abcd')
    assert record['revision'] == '0123abcd' and variant == 'old__p__3d_fullres'
    assert not record['variants'][variant]['has_fold_all']
    assert resolve(_index(), 'MIC-DKFZ/a', revision='r' * 40)[1] == 'tr__nnUNetResEncUNetLPlans__3d_fullres'


def test_check_trainer(monkeypatch):
    index = _index()
    monkeypatch.setattr(client, 'trainer_available', lambda t: t == 'tr')
    check_trainer(index, index['models'][0], 'tr__nnUNetPlans__3d_fullres')  # available: nothing happens
    record = dict(index['models'][0], variants={'x__p__c': {'trainer': 'nnUNetTrainerNew'}})
    with pytest.raises(HubError, match='packaged with nnU-Net 2.9'):
        check_trainer(index, record, 'x__p__c')
    # an inference_trainer is what builds the network
    check_trainer(index, dict(record, variants={'x__p__c': {'trainer': 'Mine', 'inference_trainer': 'tr'}}), 'x__p__c')
    external = dict(index['models'][4], needs_external_trainer=True, variants={'x__p__c': {'trainer': 'Theirs'}},
                    external_trainer={'url': 'https://x.org/repo', 'commit': 'abc', 'instructions': 'pip install .'})
    index['models'][4] = external
    with pytest.raises(HubError) as e:
        check_trainer(index, external, 'x__p__c')
    assert 'https://x.org/repo' in str(e.value) and 'pip install .' in str(e.value)
    assert 'runs without it: MIC-DKFZ/a' in str(e.value)  # the next model of the dataset


def test_check_network_classes():
    arch = {'network_class_name': 'dynamic_network_architectures.architectures.unet.PlainConvUNet',
            'arch_kwargs': {'conv_op': 'torch.nn.modules.conv.Conv3d', 'norm_op': 'torch.nn.InstanceNorm3d',
                            'dropout_op': None, 'nonlin': 'torch.nn.LeakyReLU'},
            '_kw_requires_import': ['conv_op', 'norm_op', 'dropout_op', 'nonlin']}
    plans = lambda **change: {'configurations': {'3d_fullres': {'architecture': dict(arch, **change)},
                                                 'old_format': {'UNet_class_name': 'PlainConvUNet'}}}
    check_network_classes(plans())
    for bad in [dict(network_class_name='os.system'),
                dict(network_class_name='torch.nn.modules.conv.Conv3d'),  # not a network architecture
                dict(arch_kwargs=dict(arch['arch_kwargs'], nonlin='torch.nn.modules.module.os.system')),
                dict(arch_kwargs=dict(arch['arch_kwargs'], nonlin='torch.nn.functional.relu')),  # not a class
                dict(arch_kwargs=dict(arch['arch_kwargs'], conv_op=['torch.nn.Conv3d', 'subprocess.Popen'])),
                dict(arch_kwargs=dict(arch['arch_kwargs'], norm_op='torch.nn.DoesNotExist'))]:
        with pytest.raises(HubError, match='may not import'):
            check_network_classes(plans(**bad))


def test_match_variant():
    record = _index()['models'][0]
    assert match_variant(record, 'resencunetl') == 'tr__nnUNetResEncUNetLPlans__3d_fullres'
    with pytest.raises(HubError, match='several'):
        match_variant(record, 'nnUNet')
    with pytest.raises(HubError, match='no variant'):
        match_variant(record, 'Primus')


def test_plan_cases(tmp_path):
    for n in ('a.nii.gz', 'b_0000.nii.gz', 'notes.txt'):
        (tmp_path / n).write_text('x')
    # single channel, folder: _0000 optional, other files ignored
    cases, outs, single = plan_cases([str(tmp_path)], str(tmp_path / 'out'), 1, '.nii.gz')
    assert [os.path.basename(c[0]) for c in cases] == ['a.nii.gz', 'b_0000.nii.gz']
    assert [os.path.basename(o) for o in outs] == ['a', 'b'] and single is None
    # single file in, single file out
    cases, outs, single = plan_cases([str(tmp_path / 'a.nii.gz')], 'seg.nii.gz', 1, '.nii.gz')
    assert outs == ['seg'] and single == 'seg.nii.gz'
    # two cases cannot go to one file
    with pytest.raises(HubError, match='single file'):
        plan_cases([str(tmp_path / 'a.nii.gz'), str(tmp_path / 'b_0000.nii.gz')], 'seg.nii.gz', 1, '.nii.gz')
    # multi channel: files in channel order form one case
    cases, outs, _ = plan_cases([str(tmp_path / 'a.nii.gz'), str(tmp_path / 'b_0000.nii.gz')], 'o', 2, '.nii.gz')
    assert len(cases) == 1 and len(cases[0]) == 2
    with pytest.raises(HubError, match='nnU-Net'):  # folders need nnU-Net naming for several channels
        plan_cases([str(tmp_path)], 'o', 2, '.nii.gz')
    with pytest.raises(HubError, match='reads .nii.gz'):
        plan_cases([str(tmp_path / 'notes.txt')], 'o', 1, '.nii.gz')


def test_plan_cases_never_writes_over_an_input(tmp_path, monkeypatch):
    for n in ('a.nii.gz', 'b_0000.nii.gz'):
        (tmp_path / n).write_text('x')
    # outputs are named after the case, and a.nii.gz is its own case name
    for inputs, output in (([str(tmp_path / 'a.nii.gz')], str(tmp_path)),
                           ([str(tmp_path / 'a.nii.gz')], str(tmp_path / 'a.nii.gz')),
                           ([str(tmp_path)], str(tmp_path))):
        with pytest.raises(HubError, match='would be overwritten'):
            plan_cases(inputs, output, 1, '.nii.gz')
    monkeypatch.chdir(tmp_path)
    with pytest.raises(HubError, match='would be overwritten'):
        plan_cases(['a.nii.gz'], '.', 1, '.nii.gz')
    # multi channel: the case is named after the first file
    with pytest.raises(HubError, match='would be overwritten'):
        plan_cases(['a.nii.gz', 'b_0000.nii.gz'], '.', 2, '.nii.gz')
    # b_0000.nii.gz is written as b.nii.gz next to it
    cases, outs, _ = plan_cases([str(tmp_path / 'b_0000.nii.gz')], str(tmp_path), 1, '.nii.gz')
    assert outs == [str(tmp_path / 'b')]
    # two cases with the same name from different folders
    for d in ('x', 'y'):
        (tmp_path / d).mkdir()
        (tmp_path / d / 'c.nii.gz').write_text('x')
    with pytest.raises(HubError, match='two cases'):
        plan_cases([str(tmp_path / 'x' / 'c.nii.gz'), str(tmp_path / 'y' / 'c.nii.gz')], str(tmp_path / 'out'), 1,
                   '.nii.gz')
    with pytest.raises(HubError, match='two cases'):
        check_outputs([['x/c.nii.gz'], ['y/c.nii.gz']], ['out/c.nii.gz', 'out/c.nii.gz'])


def test_hub_model_never_writes_over_an_input(tmp_path):
    class Predictor:
        def __getattr__(self, name):
            raise AssertionError(f'{name} called despite the clash')

    model = object.__new__(client.HubModel)
    model.backend, model.file_ending, model.quiet, model.num_channels = 'classic', '.nii.gz', True, 1
    model.dataset, model.predictor = {'channel_names': {'0': 'CT'}}, Predictor()
    a, b = str(tmp_path / 'a.nii.gz'), str(tmp_path / 'b.nii.gz')
    for f in (a, b):
        open(f, 'w').close()
    with pytest.raises(HubError, match='would be overwritten'):
        model.predict(a, output=a)
    with pytest.raises(HubError, match='would be overwritten'):
        model.predict_batch([a, b], [str(tmp_path / 'sa.nii.gz'), b])
    out = tmp_path / 'out'
    with pytest.raises(HubError, match='two cases'):
        model.predict_batch([a, b], [str(out / 'x.nii.gz')] * 2)
    assert not out.exists()


def test_output_layer_stays_fp32():
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    net = PlainConvUNet(1, 3, (8, 16, 32), nn.Conv3d, 3, (1, 2, 2), (1, 1, 1), 2, (1, 1), True,
                        nn.InstanceNorm3d, {'affine': True}, None, None, nn.LeakyReLU, deep_supervision=False)
    keys = half_precision_keys(net, net.state_dict())
    assert 'decoder.seg_layers.1.weight' not in keys  # the output layer used at inference
    assert 'decoder.seg_layers.0.weight' in keys  # deep supervision head, unused at inference
    assert any('encoder' in k for k in keys)


# ---- model card ----------------------------------------------------------------------------------------------------
def test_label_values():
    assert md.label_values({'background': 0, 'b': 2, 'a': 1, 'ignore': 3}) == {'b': 2, 'a': 1}
    # region-based: the i-th region is written as regions_class_order[i]
    regions = {'background': 0, 'cavity': 1, 'myocardium': [2, 3, 4], 'infarction': 3, 'no reflow': 4}
    assert md.label_values(regions, [1, 2, 3, 4]) == {'cavity': 1, 'myocardium': 2, 'infarction': 3, 'no reflow': 4}
    rows = md.label_table({'a': 'apple', 'b': 'banana'}, {'b': 2, 'a': 1})
    assert rows[2:] == ['| 0 | background | background |', '| 1 | apple | a |', '| 2 | banana | b |']


def test_usage_example():
    assert md.example_inputs({'0': 'CT'}, '.nii.gz') == ['image.nii.gz']
    assert md.example_inputs({'0': 'T2', '1': 'ADC'}, '.nii.gz') == ['t2.nii.gz', 'adc.nii.gz']
    lines = md.usage_lines('prostate', {'0': 'T2', '1': 'ADC'}, '.nii.gz')
    assert 'nnUNetv2_hub predict prostate -i t2.nii.gz adc.nii.gz -o seg.nii.gz' in lines
    assert "seg = model.predict(['t2.nii.gz', 'adc.nii.gz'])  # numpy array with the label values below" in lines


@pytest.mark.parametrize('license, per_source, allowed', [
    ('CC-BY-SA-4.0', {}, True), ('CC BY-NC 4.0', {}, True), ('CC0-1.0', {}, True),
    ('CC-BY-NC-ND-4.0', {}, False), ('unknown', {}, False),
    ('AortaSeg24 Data Usage Agreement (non-commercial research only)', {}, False),
    ('mixed', {'a': 'CC-BY-4.0', 'b': 'CC-BY-NC-ND-4.0'}, False), ('mixed', {'a': 'CC-BY-4.0', 'b': 'CC-BY-3.0'}, True),
])
def test_preview_allowed(license, per_source, allowed):
    assert md.preview_allowed({'license': license, 'license_per_source': per_source})[0] is allowed


def test_public_dataset_json():
    training = {'channel_names': {'0': 'CT'}, 'labels': {'background': 0, 'liver': 1}, 'numTraining': 3,
                'file_ending': '.nii.gz', 'note': 'internal remark', 'checked_by': ['someone'],
                'converted_by': ['someone'], 'licence': 'old key', 'description': 'raw description'}
    meta = {'dataset': 'Dataset999_Test', 'description': 'reviewed description', 'license': 'CC-BY-4.0',
            'license_per_source': {}, 'source': {'url': 'https://example.org'}, 'citation': ['A (2020)']}
    out = md.public_dataset_json(training, meta)
    assert md.public_dataset_json_problems(out) == []
    assert out['description'] == 'reviewed description' and out['reference'] == ['https://example.org']
    for k in ('channel_names', 'labels', 'numTraining', 'file_ending'):
        assert out[k] == training[k]
    assert not {'note', 'checked_by', 'converted_by', 'licence'} & set(out)
    assert md.public_dataset_json_problems(training) == ['checked_by', 'converted_by', 'licence', 'note']


def test_preview_override():
    meta = {'license': 'unknown', 'license_per_source': {}}
    assert not md.preview_allowed(meta)[0]
    assert md.preview_allowed({**meta, 'preview': 'allowed', 'preview_note': 'decided by the maintainers'})[0]
    assert not md.preview_allowed({'license': 'CC-BY-4.0', 'preview': 'not allowed'})[0]


def test_skill(tmp_path, monkeypatch):
    import argparse
    from nnunetv2.hub import cli
    text = open(cli.skill_file()).read()
    front = yaml.safe_load(text.split('---')[1])
    assert front['name'] == cli.SKILL_NAME and len(front['description']) > 100
    cli._skill(argparse.Namespace(install=None, dir=str(tmp_path / 'custom')))
    assert open(tmp_path / 'custom' / cli.SKILL_NAME / 'SKILL.md').read() == text
    monkeypatch.setenv('HOME', str(tmp_path))
    cli._skill(argparse.Namespace(install=['codex', 'gemini'], dir=None))
    for folder in ('.agents/skills', '.gemini/skills'):
        assert (tmp_path / folder / cli.SKILL_NAME / 'SKILL.md').is_file()
    cli._skill(argparse.Namespace(install=['all'], dir=None))
    assert (tmp_path / '.claude/skills' / cli.SKILL_NAME / 'SKILL.md').is_file()
    with pytest.raises(SystemExit):
        cli._skill(argparse.Namespace(install=['notanagent'], dir=None))
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)  # Windows: NUL as stdin claims to be a terminal
    monkeypatch.setattr('builtins.input', lambda *a: (_ for _ in ()).throw(EOFError))
    with pytest.raises(SystemExit, match='name the agents'):
        cli._skill(argparse.Namespace(install=[], dir=None))


def test_predict_progress_table_and_classic_watcher(tmp_path, capsys):
    import threading
    from nnunetv2.hub.client import _progress_table, _report_when_written
    report = _progress_table(['a.nii.gz', 'b.nii.gz'])
    report('preprocessed', 0, 2)
    report('exported', 1, 2)
    report('failed', 0, 2)
    header, first, second = capsys.readouterr().err.splitlines()
    assert header.split() == ['case', 'elapsed', 'output']
    assert first.split()[0] == '2/2' and first.endswith('b.nii.gz')
    assert second.endswith('a.nii.gz  FAILED')
    assert header.index('elapsed') + len('elapsed') == first.index(' s ') + 2  # columns line up

    # classic batches: a case is reported once its file is there; after stop, a last look catches the rest
    files = [str(tmp_path / f'case_{i}.nii.gz') for i in range(3)]
    seen, stop = [], threading.Event()
    open(files[1], 'w').close()
    watcher = threading.Thread(target=_report_when_written, args=(files, lambda e, i, n: seen.append(i), stop))
    watcher.start()
    while not seen:
        stop.wait(0.05)
    for f in (files[0], files[2]):
        open(f, 'w').close()
    stop.set()
    watcher.join(5)
    assert not watcher.is_alive() and seen[0] == 1 and sorted(seen) == [0, 1, 2]


def test_classic_batch_keeps_the_probabilities_and_properties(tmp_path):
    from nnunetv2.utilities.serialization import PROPERTIES_SUFFIX

    class Predictor:  # writes what predict_from_files writes, plus its dataset.json
        def predict_from_files(self, lists, truncs, save_probabilities, **kwargs):
            for t in truncs:
                exts = ('.nii.gz', '.npz', PROPERTIES_SUFFIX) if save_probabilities else ('.nii.gz',)
                for ext in exts:
                    open(t + ext, 'w').close()
            open(os.path.join(os.path.dirname(truncs[0]), 'dataset.json'), 'w').close()

    model = object.__new__(client.HubModel)
    model.backend, model.file_ending, model.quiet, model.num_channels = 'classic', '.nii.gz', True, 1
    model.dataset, model.predictor = {'channel_names': {'0': 'CT'}}, Predictor()
    model.num_processes_preprocessing = model.num_processes_export = 1
    (tmp_path / 'in').mkdir()
    (tmp_path / 'in' / 'a.nii.gz').write_text('x')
    out = tmp_path / 'out'
    model.predict_batch([str(tmp_path / 'in' / 'a.nii.gz')], [str(out / 'a.nii.gz')], save_probabilities=True)
    assert sorted(os.listdir(out)) == sorted(['a.nii.gz', 'a.npz', 'a' + PROPERTIES_SUFFIX])


def test_dataset_modality_prefers_the_recorded_imaging_modality():
    from nnunetv2.hub.client import dataset_modality
    assert dataset_modality({'channel_names': {'0': 'nonCT'}, 'imaging_modality': {'0': ['CT', 'MRI']}}) == 'CT+MRI'
    assert dataset_modality({'channel_names': {'0': 'CT', '1': 'PT'}, 'imaging_modality': {'0': 'CT', '1': 'PET'}}) \
        == 'CT+PET'
    assert dataset_modality({'channel_names': {'0': 'nonCT'}}) == 'other'  # not recorded: guessed from the names
    assert dataset_modality({'channel_names': {'0': 'nonCT'}, 'imaging_modality': None}) == 'other'


def test_search_modality_and_words():
    from nnunetv2.hub.client import modality, search
    assert modality(['CT']) == 'CT' and modality(['CTA']) == 'CT'
    assert modality(['T1', 't1gd', 'FLAIR']) == 'MRI' and modality(['T2', 'ADC', 'PD-W']) == 'MRI'
    assert modality(['CT', 'PET']) == 'CT+PET' and modality(['noNorm']) == 'other'
    assert modality(['ceT1']) == 'MRI' and modality(['ssfp']) == 'MRI' and modality(['reg_IR', 'reg_T1']) == 'MRI'
    assert modality(['MRA/CTA']) == 'CT+MRI' and modality(['ceCT']) == 'CT'

    def model(repo, ds):
        return {'repo_id': repo, 'dataset': ds, 'tier': 'official', 'cv_dice': 0.9, 'best_variant': 'v',
                'weights_license': 'CC-BY-4.0', 'needs_external_trainer': False}

    def dataset(short, labels, channels, description, repo):
        return {'short_name': short, 'labels': labels, 'channel_names': channels, 'description': description,
                'license': 'CC0-1.0', 'models': [repo]}

    index = {'models': [model('m1', 'D1'), model('m2', 'D2')],
             'datasets': {'D1': dataset('liver-ct', {'liver': 'liver'}, {'0': 'CT'}, 'contrast-enhanced scans', 'm1'),
                          'D2': dataset('prostate-mri', {'tumor': 'tumor'}, {'0': 'T2', '1': 'ADC'},
                                        'structure of the prostate', 'm2')}}
    assert [r['model'] for r in search(index, text='ct')] == ['m1']  # not "contrast" or "structure"
    assert [r['model'] for r in search(index, modality='MRI')] == ['m2']
    assert [r['model'] for r in search(index, text='prostate', modality='CT')] == []


def test_search_order_matched_labels_and_table():
    from nnunetv2.hub.cli import search_table
    from nnunetv2.hub.client import search

    def entry(short, labels, dice, models=1):
        ds = {'short_name': short, 'labels': {k: k for k in labels}, 'label_values': {k: i + 1 for i, k in
              enumerate(labels)}, 'channel_names': {'0': 'CT'}, 'description': 'abdominal CT', 'license': 'CC0-1.0',
              'models': [f'org/{short}{i}' for i in range(models)]}
        variant = {'cv_dice_per_label': {str(i + 1): d for i, d in enumerate(dice)}}
        return ds, [{'repo_id': f'org/{short}{i}', 'dataset': short, 'tier': 'official', 'cv_dice': 0.9,
                     'best_variant': 'v', 'variants': {'v': variant}, 'weights_license': 'CC-BY-4.0',
                     'needs_external_trainer': False} for i in range(models)]

    index = {'datasets': {}, 'models': []}
    for short, labels, dice, models in [
            ('many', ['left kidney', 'right kidney', 'liver', 'spleen'], [.9, .8, .95, .9], 1),
            ('kid', ['kidney', 'kidney tumor'], [.97, .85], 1), ('kids', ['kidneys'], [.9], 2),
            ('organs', ['kidney', 'liver', 'spleen'], [.96, .97, .95], 1), ('lung', ['lung'], [.98], 1)]:
        ds, ms = entry(short, labels, dice, models)
        index['datasets'][short] = ds
        index['models'] += ms
    rows = search(index, label='kidney')
    # exact label first (fewer labels first), then whole word, then partial
    assert [r['model'] for r in rows] == ['org/kid0', 'org/organs0', 'org/many0', 'org/kids0', 'org/kids1']
    assert rows[0]['matched_labels'] == [{'label': 'kidney', 'value': 1, 'cv_dice': .97},
                                         {'label': 'kidney tumor', 'value': 2, 'cv_dice': .85}]
    assert [l['label'] for l in rows[2]['matched_labels']] == ['left kidney', 'right kidney']
    assert [r['model'] for r in search(index, text='kidney')] == [r['model'] for r in rows]
    assert [r['short_name'] for r in search(index)] == ['kid', 'kids', 'kids', 'lung', 'many', 'organs']
    table = search_table(rows).splitlines()
    assert table[0].split() == ['name', 'inputs', 'weights', 'license', 'rank', 'labels', '(CV', 'Dice', 'of', 'the',
                                'matching', 'ones)']
    assert table[1].split() == ['kid', 'CT', 'CC-BY-4.0', 'kidney', '0.97,', 'kidney', 'tumor', '0.85']
    assert table[2].split()[-4:] == ['0.96', '(+2', 'other', 'labels)']
    assert table[4].split()[:5] == ['kids', 'CT', 'CC-BY-4.0', '1', 'of'] and table[5].split()[0] == 'org/kids1'
    assert 'Compare it only between models of the same dataset' in search_table(rows)
    assert search_table([]) == 'no matching model'
    bold = search_table(rows, bold=True).splitlines()
    assert bold[0] == table[0] and bold[1].startswith('\033[1mkid\033[0m ') and '\033' not in bold[1][12:]
    assert bold[1].replace('\033[1m', '').replace('\033[0m', '') == table[1]


def test_info_text_sections_labels_variants_and_wrapping():
    import re
    from nnunetv2.hub.cli import info_text
    url = 'https://doi.org/10.1000/' + 'x' * 80  # longer than the line: must stay whole
    ds = {'short_name': 'kid', 'source': {'name': 'KID challenge'}, 'description': 'Abdominal CT. ' * 20,
          'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz', 'license': 'CC-BY-4.0',
          'labels': {'kidney': 'kidney', 'tumor': 'kidney tumor', 'rare': 'rare thing'},
          'label_values': {'tumor': 2, 'kidney': 1, 'rare': 3}, 'acknowledgement': 'Data from KID.'}
    variant = {'cv_dice': .91, 'num_parameters': 31e6, 'patch_size': [128, 128, 128],
               'spacing': [2.9999985456466676, 0.9583333134651184, 0.8],  # rounded to 4 significant digits
               'mirroring_axes': [0, 1, 2], 'has_fold_all': True, 'weights_half_precision': True}
    record = {'repo_id': 'org/kid', 'revision': '0123456789abcdef', 'tier': 'official', 'nnunet_dataset': 'Dataset1_K',
              'weights_license': 'CC-BY-NC-4.0', 'needs_external_trainer': False,
              'variants': {'small': variant, 'large': dict(variant, cv_dice=.93, num_parameters=102e6)}}
    dice = {'kidney': .97, 'tumor': .85, 'rare': float('nan')}  # NaN: the label occurs in no reference case
    text = info_text(record, 'small', ds, ['all'], [f'Someone (2020). A paper. {url}'], dice, width=79)
    lines = text.splitlines()
    assert lines[0] == 'org/kid  @01234567  (official)'
    assert [l.split()[0] for l in lines[1:] if l and not l.startswith(' ')] == [
        'Dataset', 'Input', 'Labels', 'License', 'Variants', 'Cite']
    assert 'Variants  (* = runs by default, folds all)' in lines
    assert '  channels    0: CT  (in this order)' in lines and '  required    acknowledgement: Data from KID.' in lines
    rows = lines[lines.index('  value  CV Dice  name') + 1:][:3]  # sorted by output value, NaN shown as n/a
    assert [r.split() for r in rows] == [['1', '0.97', 'kidney'], ['2', '0.85', 'kidney', 'tumor'],
                                         ['3', 'n/a', 'rare', 'thing']]
    assert re.search(r'^    large\s+CV Dice 0\.9300$', text, re.M)  # best variant first, the selected one marked
    assert re.search(r'^  \* small\s+CV Dice 0\.9100$', text, re.M)
    assert '31 M params, patch 128 x 128 x 128, spacing 3 x 0.9583 x 0.8' in text
    assert url in text and all(len(l) <= 79 for l in lines if url not in l)
    bold = info_text(record, 'small', ds, ['all'], [url], dice, bold=True, width=79)
    assert bold.startswith('\033[1morg/kid\033[0m  @') and '\033[1msmall\033[0m' in bold
    assert re.sub(r'\033\[[01]m', '', bold) == info_text(record, 'small', ds, ['all'], [url], dice, width=79)
    # optional fields may be missing; a five-fold ensemble gets no fold-all note
    for k in ('description', 'source', 'acknowledgement'):
        ds.pop(k)
    text = info_text(record, 'small', ds, ['0', '1', '2', '3', '4'], [], {}, width=40)
    assert '  about' in text.splitlines() and 'fold all: one network' not in text
    assert 'folds 0,1,2,3,4)' in ' '.join(text.split())


def test_forwarding_tqdm_counts_bytes_once():
    from nnunetv2.hub.client import _forwarding_tqdm

    class Bar:
        n = 0

        def update(self, k):
            self.n += k

    bar = Bar()
    cls = _forwarding_tqdm(bar)
    assert callable(getattr(cls, 'update_transfer', None))  # Xet then reports through it once, not twice
    a = cls(total=100, initial=10)  # resumed download: 10 bytes were already there
    assert bar.n == 10
    a.update_transfer(40)  # Xet: received bytes run ahead of the written ones
    a.update(20)  # 30 written, 40 received: the file counts 40
    assert bar.n == 40
    a.update(70)  # all written; received never pushes a file past its size
    a.update_transfer(200)
    assert bar.n == 100
    b = cls(total=50)  # plain HTTP: only written bytes
    b.update(25)
    b.set_postfix_str('1 MB/s')
    b.set_transfer_postfix_str('1 MB/s')
    b.close()
    assert bar.n == 125


def test_label_dice_regions():
    from nnunetv2.hub.client import dice_key, label_dice
    assert dice_key(2) == '2' and dice_key([3]) == '(3,)' and dice_key([1, 2, 3]) == '(1, 2, 3)'
    # kits2023-like: output values from regions_class_order, CV Dice keyed by the regions as summary.json names them
    ds = {'labels': {'kidney': 'kidney and masses', 'masses': 'masses', 'tumor': 'tumor'},
          'label_values': {'kidney': 1, 'masses': 3, 'tumor': 2}, 'region_based': True,
          'regions': {'kidney': [1, 2, 3], 'masses': [2, 3], 'tumor': 2}}
    variant = {'cv_dice_per_label': {'(1, 2, 3)': .97, '(2, 3)': .86, '2': .82}}
    assert label_dice(ds, variant) == {'kidney': .97, 'masses': .86, 'tumor': .82}
    del ds['regions']  # index without region definitions: only the single-label region is found
    assert label_dice(ds, variant) == {'kidney': None, 'masses': None, 'tumor': .82}
    assert label_dice({'label_values': {'liver': 1}}, {'cv_dice_per_label': {'1': .9}}) == {'liver': .9}
    assert label_dice({'label_values': {'liver': 1}}, None) == {'liver': None}


@pytest.mark.parametrize('direction', [(1, 0, 0, 0, 1, 0, 0, 0, 1), (-1, 0, 0, 0, 1, 0, 0, 0, -1),
                                       (0, 0, 1, 1, 0, 0, 0, 1, 0)])
def test_view_coordinates(tmp_path, direction):
    """Label boxes and the --at point come back in voxel indices (i, j, k) of the file, whatever its orientation."""
    import numpy as np
    import SimpleITK as sitk
    from nnunetv2.hub.view import render_views
    arr = np.zeros((20, 30, 40), np.int16)  # (k, j, i)
    arr[5:9, 10:20, 3:7] = 1                # i 3-6, j 10-19, k 5-8
    arr[12:14, 2:4, 30:35] = 2              # i 30-34, j 2-3, k 12-13
    for name, a in (('img', arr * 100), ('seg', arr)):
        im = sitk.GetImageFromArray(a)
        im.SetSpacing((0.8, 0.9, 2.5))
        im.SetDirection(direction)
        sitk.WriteImage(im, str(tmp_path / f'{name}.nii.gz'))
    summary = render_views(str(tmp_path / 'img.nii.gz'), str(tmp_path / 'seg.nii.gz'), str(tmp_path / 'v.png'))
    assert (tmp_path / 'v.png').is_file()
    boxes = {s['value']: s['bbox_ijk'] for s in summary['labels']}
    assert boxes[1] == [[3, 6], [10, 19], [5, 8]] and boxes[2] == [[30, 34], [2, 3], [12, 13]]
    assert abs(summary['labels'][0]['volume_ml'] - 4 * 10 * 4 * 0.8 * 0.9 * 2.5 / 1000) < 1e-6
    summary = render_views(str(tmp_path / 'img.nii.gz'), str(tmp_path / 'seg.nii.gz'), str(tmp_path / 'v2.png'),
                           at=(31, 3, 12), style='contour', crop=5)
    assert summary['point_ijk'] == [31, 3, 12]


def test_label_stats_components():
    import numpy as np
    from nnunetv2.hub.view import label_stats
    seg = np.zeros((5, 5, 5), np.uint8)
    seg[0, 0, 0] = seg[1, 1, 1] = 1  # touch only at a corner: one piece
    seg[4, 4, 4] = 1  # apart: a second one
    seg[0, 4, 0] = seg[1, 4, 1] = 2  # touch at an edge
    stats = label_stats(seg, (1, 1, 1), lambda p: list(p))
    assert [(s['value'], s['components']) for s in stats] == [(1, 2), (2, 1)]


def test_view3d(tmp_path):
    """Surfaces are the segmentation as it is (every component, also one-voxel specks), and the 3D view renders."""
    import numpy as np
    import SimpleITK as sitk
    from scipy.ndimage import label
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from nnunetv2.hub.view import render_3d
    from nnunetv2.hub.view3d import label_surfaces
    arr = np.zeros((16, 40, 40), np.int16)  # (k, j, i)
    zz, yy, xx = np.mgrid[:16, :40, :40]
    arr[((zz - 8) * 2.5) ** 2 + ((yy - 20) * 0.8) ** 2 + ((xx - 15) * 0.8) ** 2 < 8 ** 2] = 1  # a ball
    arr[4:12, 15:25, 28:34] = 2             # a box
    arr[1, 2, 2] = 1                        # a one-voxel speck of label 1
    for spacing in ((0.8, 0.8, 2.5), (1.0, 1.0, 1.0)):  # (x, y, z): thick slices and isotropic
        for smooth in (True, False):
            surfaces = label_surfaces(arr, spacing[::-1], smooth=smooth)
            assert set(surfaces) == {1, 2}
            for v, (verts, faces, normals) in surfaces.items():
                assert len(faces) == len(normals) and faces.max() < len(verts)
                # every component is there, the speck too, and nothing is merged
                i, j = faces.ravel(), faces[:, [1, 2, 0]].ravel()
                pieces = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(verts),) * 2))[0]
                assert pieces == label(arr == v)[1]
                if not smooth:  # exactly the voxels: within half a voxel of them
                    box = np.argwhere(arr == v)
                    assert (verts.min(0) >= (box.min(0) - 0.5)[::-1] * spacing - 1e-6).all()
                    assert (verts.max(0) <= (box.max(0) + 0.5)[::-1] * spacing + 1e-6).all()
    for name, a in (('img', arr * 100 + 10), ('seg', arr)):
        im = sitk.GetImageFromArray(a)
        im.SetSpacing((0.8, 0.8, 2.5))
        sitk.WriteImage(im, str(tmp_path / f'{name}.nii.gz'))
    summary = render_3d(str(tmp_path / 'img.nii.gz'), str(tmp_path / 'seg.nii.gz'), str(tmp_path / 'v3d.png'),
                        frame=(800, 600))
    assert (tmp_path / 'v3d.png').is_file() and [s['components'] for s in summary['labels']] == [2, 1]
    render_3d(str(tmp_path / 'img.nii.gz'), str(tmp_path / 'seg.nii.gz'), str(tmp_path / 'v3d_2.png'), label=2,
              crop=5, frame=(800, 600))
    render_3d(str(tmp_path / 'img.nii.gz'), str(tmp_path / 'seg.nii.gz'), str(tmp_path / 'v3d_3.png'), opacity=0.65,
              smooth=False, frame=(800, 600))
    assert (tmp_path / 'v3d_2.png').is_file() and (tmp_path / 'v3d_3.png').is_file()


# ---- models without a cross-validation (packaged fold_all_only) ----------------------------------------------------
def test_cards_without_cross_validation():
    from nnunetv2.hub.registry import render_dataset_card
    from nnunetv2.hub.results import CV_DICE_DEFINITION, cv_dice_text
    assert cv_dice_text(None) == 'n/a' and cv_dice_text(0.87654) == '0.8765'
    v = 'nnUNetTrainer__nnUNetPlans__3d_fullres'
    dataset_meta = {'short_name': 'release-x', 'description': 'a release model', 'license': 'CC-BY-NC-4.0',
                    'source': {'name': 'X', 'url': 'https://x.org'}, 'labels': {'liver': 'liver'},
                    'data_changes': 'none', 'results_note': 'There is no cross-validation.'}
    info = {'dataset': 'Dataset999_X', 'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz',
            'labels': {'background': 0, 'liver': 1}, 'regions_class_order': None, 'num_training_cases': 1683,
            'cross_validation': False, 'default_variant': v,
            'variants': {v: {'trainer': 'nnUNetTrainer', 'inference_trainer': None, 'plans': 'nnUNetPlans',
                             'cv_dice': None, 'cv_dice_per_label': None, 'has_fold_all': True,
                             'mirroring_axes': None, 'patch_size': [192, 192, 192],
                             'spacing': [1.5, 1.5000000123, 1.5], 'num_parameters': 102451200,
                             'network': 'PlainConvUNet'}}}
    card = md.render_readme(dataset_meta, {'weights_license': 'CC-BY-NC-4.0'}, info)
    assert '## Cross-validation results' not in card and CV_DICE_DEFINITION not in card
    assert 'not cross-validated' in card and 'all 1683 training cases' in card and 'no cross-validation' in card
    assert f'runs `{v}` with fold_all.' in card  # no test-time mirroring
    assert f'| `{v}` | U-Net (nnU-Net default) | 192 x 192 x 192 | 1.5 x 1.5 x 1.5 | 102 M | no |' in card
    # custom plans: network class, plans, planner and the note from hub.yaml
    w = 'nnUNetTrainer__myPlans__3d_fullres'
    info['variants'][w] = dict(info['variants'][v], plans='myPlans', network='ResidualEncoderUNet', batch_size=16,
                               planner='myPlanner', mirroring_axes=[0, 1, 2])
    card = md.render_readme(dataset_meta, {'weights_license': 'CC-BY-NC-4.0',
                                           'variant_notes': {w: 'ResEnc L network, larger patch.'}}, info)
    assert f'| `{w}` | ResEnc, custom plans `myPlans` | 192 x 192 x 192 | 1.5 x 1.5 x 1.5 | 102 M | axes 0, 1, 2 |' in card
    assert f'- `{w}` uses custom plans (`myPlans`, planner `myPlanner`, batch size 16): ResEnc L network, larger patch.' in card
    card = md.render_readme(dataset_meta, {'weights_license': 'CC-BY-NC-4.0'}, dict(info, default_variant=w))
    assert f'runs `{w}` with fold_all, without test-time mirroring; `--tta` adds it' in card  # TTA is opt-in
    del info['variants'][w]
    ds = {'short_name': 'release-x', 'description': 'd', 'source': {'name': 'X', 'url': 'https://x.org'},
          'license': 'CC-BY-NC-4.0', 'license_per_source': {}, 'data_changes': 'none', 'obligations': [],
          'citation': [], 'labels': {'liver': 'liver'}, 'label_values': {'liver': 1}, 'models': ['MIC-DKFZ/x']}
    model = {'repo_id': 'MIC-DKFZ/x', 'revision': 'r' * 40, 'best_variant': v, 'cv_dice': None,
             'cross_validation': False, 'weights_license': 'CC-BY-NC-4.0', 'tier': 'official'}
    dcard = render_dataset_card(ds, [model])
    assert '| n/a |' in dcard and 'Not cross-validated' in dcard and CV_DICE_DEFINITION not in dcard
    # cross-validated models render as before
    model.update(cv_dice=0.9, cross_validation=True)
    dcard = render_dataset_card(ds, [model])
    assert '| 0.9000 |' in dcard and CV_DICE_DEFINITION in dcard


def test_card_dims():
    from nnunetv2.hub.metadata import _dims  # spacings with 4 significant digits, patch sizes as integers
    assert _dims([2.9999985456466676, 0.9583333134651184, 0.8]) == '3 x 0.9583 x 0.8'
    assert _dims([96, 224, 224]) == '96 x 224 x 224' and _dims(None) == '?'


def test_register_without_cross_validation(monkeypatch):
    import json
    from nnunetv2.hub import registry as reg
    files = {('me/x', 'model_info.json'): json.dumps({'dataset': 'Dataset999_X', 'cross_validation': False,
                                                      'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz',
                                                      'labels': {'background': 0, 'a': 1}}),
             ('me/x', 'dataset.yaml'): 'short_name: release-x\n'}
    registry_files = set()
    commits = []

    class Api:
        def model_info(self, repo, revision=None):
            return type('I', (), {'sha': 's' * 40})()

        def repo_info(self, *a, **k):
            pass

        def list_repo_files(self, *a, **k):
            return sorted(registry_files)

        def create_commit(self, repo, ops, **k):
            commits.append([o.path_in_repo for o in ops])
            return type('C', (), {'commit_url': 'url', 'pr_url': 'pr'})()

    def download(repo, filename, revision=None, repo_type='model', token=None):
        if (repo, filename) in files:
            return files[(repo, filename)]
        if filename == 'index.json':
            return json.dumps({'datasets': {'release-x': {
                'models': index_models, 'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz',
                'label_values': reg.label_values({'background': 0, 'a': 1}, None)}}})
        if filename.endswith('dataset.yaml'):
            return 'short_name: release-x\n'
        raise FileNotFoundError(filename)

    monkeypatch.setattr(reg, '_api', lambda token=None: Api())
    monkeypatch.setattr(reg, '_download_text', download)
    monkeypatch.setattr(reg, '_index_operations', lambda *a, **k: [])
    index_models = []
    reg.register('me/x', registry='reg', create_pr=False)  # new dataset: dataset.yaml, no splits
    assert 'datasets/release-x/dataset.yaml' in commits[-1]
    assert not any(p.endswith('splits_final.json') for p in commits[-1])
    registry_files |= {'README.md', 'index.json', 'datasets/release-x/dataset.yaml', 'models/me__x.yaml'}
    index_models = ['me/x']
    reg.register('me/x', registry='reg', create_pr=False)  # the same model again (re-release): fine
    files[('me/y', 'model_info.json')] = files[('me/x', 'model_info.json')]
    files[('me/y', 'dataset.yaml')] = files[('me/x', 'dataset.yaml')]
    with pytest.raises(RuntimeError, match='dataset of its own'):
        reg.register('me/y', registry='reg', create_pr=False)  # another model cannot join it


# ---- models trained on non-public data -----------------------------------------------------------------------------
def test_private_data_template_and_validation():
    dataset_json = {'labels': {'background': 0, 'muscle': 1}, 'license': 'CC-BY-4.0', 'name': 'BodyComp',
                    'description': 'abdominal CT', 'file_ending': '.nii.gz', 'channel_names': {'0': 'CT'}}
    meta = yaml.safe_load(md.dataset_template('Dataset900_BodyComp', dataset_json, None, private_data=True))
    # the license of an in-house dataset.json is not taken over; the URL is optional
    assert meta['private_data'] is True and meta['license'] == md.NON_PUBLIC_LICENSE
    assert meta['source']['url'] is None and meta['data_permission'] == 'TODO'
    # the uploader is asked what to publish from the cases: predictions and a preview image
    assert meta['share_predictions'] == 'TODO' and meta['preview'] == 'TODO'
    meta.update(data_changes='none', imaging_modality={'0': 'CT'})
    problems = md.validate_dataset_meta(meta, 'Dataset900_BodyComp', dataset_json)
    assert sorted(problems) == ['dataset.yaml: data_permission is still TODO', 'dataset.yaml: preview is still TODO',
                                'dataset.yaml: share_predictions is still TODO']
    meta.update(data_permission='Approved by the data protection office of the hospital (ref. 123)',
                share_predictions=False, preview='not allowed')
    assert md.validate_dataset_meta(meta, 'Dataset900_BodyComp', dataset_json) == []
    meta['share_predictions'] = 'no'
    assert 'dataset.yaml: share_predictions must be true or false' in \
        md.validate_dataset_meta(meta, 'Dataset900_BodyComp', dataset_json)
    # a preview shows a cross-validation prediction: only with shared predictions, and only when asked for
    meta.update(share_predictions=False, preview='allowed', preview_note='we may show one case')
    assert any('needs share_predictions: true' in p
               for p in md.validate_dataset_meta(meta, 'Dataset900_BodyComp', dataset_json))
    assert md.preview_allowed(meta) == (False, 'the data is not public')
    meta['share_predictions'] = True
    assert md.validate_dataset_meta(meta, 'Dataset900_BodyComp', dataset_json) == []
    assert md.preview_allowed(meta)[0] is True
    meta['preview'] = 'not allowed'
    assert md.preview_allowed(meta) == (False, 'the data is not public')
    for bad in ('', None):
        meta['data_permission'] = bad
        assert any('data_permission is required' in p
                   for p in md.validate_dataset_meta(meta, 'Dataset900_BodyComp', dataset_json))
    # public data still needs the URL
    public = yaml.safe_load(md.dataset_template('Dataset900_BodyComp', dataset_json, None))
    assert 'private_data' not in public and public['source']['url'] == 'TODO' and public['license'] == 'CC-BY-4.0'
    public['source']['url'] = None
    assert 'dataset.yaml: source.url is required' in md.validate_dataset_meta(public, 'Dataset900_BodyComp',
                                                                              dataset_json)
    # the weights license is never derived from non-public data
    hub = yaml.safe_load(md.hub_template('Dataset900_BodyComp', md.NON_PUBLIC_LICENSE, False, ['tr__p__3d_fullres']))
    assert hub['weights_license'] == 'TODO'


def test_without_cases():
    from nnunetv2.hub.results import pool_summaries, ranking_dice, without_cases
    pooled = pool_summaries([{'metric_per_case': [_case('a.nii.gz', 0.8, 0.6)]},
                             {'metric_per_case': [_case('b.nii.gz', 0.9, 0.4), _case('c.nii.gz', 1.0, 0.5)]}])
    published = without_cases(pooled)
    assert published == {'mean': pooled['mean'], 'foreground_mean': pooled['foreground_mean'], 'num_cases': 3}
    assert 'a.nii.gz' not in str(published) and ranking_dice(pooled) is not None


def _private_meta():
    return {'short_name': 'bodycomp-x', 'description': 'body composition CT', 'license': md.NON_PUBLIC_LICENSE,
            'private_data': True, 'data_permission': 'Approved by the ethics board (ref. 42)',
            'source': {'name': 'In-house CT, Hospital X', 'url': None}, 'labels': {'muscle': 'skeletal muscle'},
            'data_changes': 'none'}


def test_cards_private_data():
    from nnunetv2.hub.registry import render_dataset_card
    from nnunetv2.hub.results import CV_DICE_DEFINITION
    v = 'nnUNetTrainer__nnUNetPlans__3d_fullres'
    info = {'dataset': 'Dataset900_BodyComp', 'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz',
            'labels': {'background': 0, 'muscle': 1}, 'regions_class_order': None, 'num_training_cases': 300,
            'cross_validation': True, 'private_data': True, 'predictions_published': False, 'default_variant': v,
            'variants': {v: {'trainer': 'nnUNetTrainer', 'inference_trainer': None, 'plans': 'nnUNetPlans',
                             'cv_dice': 0.91, 'cv_dice_per_label': {'1': 0.91}, 'has_fold_all': False,
                             'mirroring_axes': [0, 1, 2], 'patch_size': [128, 128, 128], 'spacing': [1, 1, 1],
                             'num_parameters': 31e6, 'network': 'PlainConvUNet'}}}
    card = md.render_readme(_private_meta(), {'weights_license': 'CC-BY-4.0'}, info)
    assert '## Cross-validation results' in card and '| 0.9100 |' in card and CV_DICE_DEFINITION in card
    assert 'cross-validated on non-public data' in card and 'next to the splits' not in card
    assert '- Source: In-house CT, Hospital X\n' in card and '- Data license: non-public' in card
    assert '- Permission to publish models trained on this data: Approved by the ethics board (ref. 42)' in card
    assert 'The data they were trained on is not public.' in card
    # with shared predictions the card points to them, and still says that nobody can reproduce the numbers
    shared = md.render_readme(_private_meta(), {'weights_license': 'CC-BY-4.0'}, dict(info, predictions_published=True))
    assert 'Every fold\'s validation predictions' in shared and 'nobody else can check or reproduce' in shared
    assert 'Published are only the results averaged' not in shared
    ds = dict(_private_meta(), license_per_source={}, obligations=[], citation=[], label_values={'muscle': 1},
              models=['someone/bodycomp'], channel_names={'0': 'CT'}, file_ending='.nii.gz')
    model = {'repo_id': 'someone/bodycomp', 'revision': 'r' * 40, 'best_variant': v, 'cv_dice': 0.91,
             'cross_validation': True, 'private_data': True, 'predictions_published': False,
             'weights_license': 'CC-BY-4.0', 'tier': 'community'}
    dcard = render_dataset_card(ds, [model])
    assert 'Cross-validated on non-public data' in dcard and 'splits_final.json in this folder' not in dcard
    assert '| 0.9100 |' in dcard and 'per-case values are not published' in dcard
    assert '- Source: In-house CT, Hospital X\n' in dcard and 'ethics board (ref. 42)' in dcard
    model['predictions_published'] = True
    dcard = render_dataset_card(ds, [model])
    assert 'splits_final.json in this folder). The data is not public, so nobody else can check' in dcard
    assert 'per-case values are not published' not in dcard


def test_search_and_info_mark_private_data():
    from nnunetv2.hub.cli import info_text, search_table
    from nnunetv2.hub.client import search
    ds = {'short_name': 'bodycomp-x', 'labels': {'muscle': 'skeletal muscle'}, 'label_values': {'muscle': 1},
          'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz', 'description': 'body composition CT',
          'license': md.NON_PUBLIC_LICENSE, 'private_data': True, 'data_permission': 'ethics board (ref. 42)',
          'source': {'name': 'In-house CT', 'url': None}, 'models': ['someone/bodycomp']}
    variant = {'cv_dice': .91, 'cv_dice_per_label': {'1': .91}, 'num_parameters': 31e6, 'patch_size': [128] * 3,
               'spacing': [1, 1, 1], 'mirroring_axes': [0, 1, 2], 'has_fold_all': False}
    record = {'repo_id': 'someone/bodycomp', 'revision': 'r' * 40, 'dataset': 'bodycomp-x', 'tier': 'community',
              'nnunet_dataset': 'Dataset900_BodyComp', 'cv_dice': .91, 'best_variant': 'v', 'variants': {'v': variant},
              'weights_license': 'CC-BY-4.0', 'needs_external_trainer': False, 'private_data': True}
    rows = search({'datasets': {'bodycomp-x': ds}, 'models': [record]}, label='muscle')
    assert rows[0]['private_data'] is True
    assert '[community]  [non-public data]' in search_table(rows) and 'no cross-validation' not in search_table(rows)
    text = ' '.join(info_text(record, 'v', ds, ['0', '1', '2', '3', '4'], [], {'muscle': .91}).split())
    assert 'data not public: nobody else can check or reproduce the CV Dice' in text
    assert 'permission ethics board (ref. 42)' in text


def test_register_private_data(monkeypatch):
    import json
    from nnunetv2.hub import registry as reg
    info = {'dataset': 'Dataset900_BodyComp', 'cross_validation': True, 'private_data': True,
            'predictions_published': False, 'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz', 'labels': {'background': 0, 'muscle': 1}}
    files = {('me/x', 'model_info.json'): json.dumps(info),
             ('me/x', 'dataset.yaml'): 'short_name: bodycomp-x\nprivate_data: true\n'}
    registry_files, commits, index_models = set(), [], []

    class Api:
        def model_info(self, repo, revision=None):
            return type('I', (), {'sha': 's' * 40})()

        def repo_info(self, *a, **k):
            pass

        def list_repo_files(self, *a, **k):
            return sorted(registry_files)

        def create_commit(self, repo, ops, **k):
            commits.append(([o.path_in_repo for o in ops], k.get('commit_description')))
            return type('C', (), {'commit_url': 'url', 'pr_url': 'pr'})()

    def download(repo, filename, revision=None, repo_type='model', token=None):
        if (repo, filename) in files:
            return files[(repo, filename)]
        if filename == 'index.json':
            return json.dumps({'datasets': {'bodycomp-x': {
                'models': index_models, 'channel_names': {'0': 'CT'}, 'file_ending': '.nii.gz',
                'label_values': reg.label_values(info['labels'], None)}}})
        if filename == 'datasets/bodycomp-x/dataset.yaml':
            return files[('me/x', 'dataset.yaml')]
        raise FileNotFoundError(filename)  # e.g. splits_final.json, which a private-data model does not have

    monkeypatch.setattr(reg, '_api', lambda token=None: Api())
    monkeypatch.setattr(reg, '_download_text', download)
    monkeypatch.setattr(reg, '_index_operations', lambda *a, **k: [])
    reg.register('me/x', registry='reg', create_pr=True)  # a new dataset of its own, without splits
    paths, description = commits[-1]
    assert 'datasets/bodycomp-x/dataset.yaml' in paths and not any(p.endswith('splits_final.json') for p in paths)
    assert 'non-public data: check data_permission' in description
    registry_files |= {'README.md', 'index.json', 'datasets/bodycomp-x/dataset.yaml', 'models/me__x.yaml'}
    index_models.append('me/x')
    reg.register('me/x', registry='reg', create_pr=False)  # the same model again: fine
    # no other model joins it, neither another private one nor a cross-validated public one
    files[('me/y', 'model_info.json')] = files[('me/x', 'model_info.json')]
    files[('me/y', 'dataset.yaml')] = files[('me/x', 'dataset.yaml')]
    with pytest.raises(RuntimeError, match='without published splits'):
        reg.register('me/y', registry='reg', create_pr=False)
    files[('me/z', 'model_info.json')] = json.dumps(dict(info, private_data=False))
    files[('me/z', 'dataset.yaml')] = 'short_name: bodycomp-x\n'
    files[('me/z', 'Dataset900_BodyComp/splits_final.json')] = json.dumps([{'train': ['a'], 'val': ['b']}])
    with pytest.raises(RuntimeError, match='without published splits'):
        reg.register('me/z', registry='reg', create_pr=False)
    # model_info.json and dataset.yaml must agree
    files[('me/w', 'model_info.json')] = files[('me/x', 'model_info.json')]
    files[('me/w', 'dataset.yaml')] = 'short_name: other\n'
    with pytest.raises(RuntimeError, match='disagree'):
        reg.register('me/w', registry='reg', create_pr=False)
    # shared predictions: the splits are published, and further models of the same data can join
    files[('me/s', 'model_info.json')] = json.dumps(dict(info, predictions_published=True))
    files[('me/s', 'dataset.yaml')] = 'short_name: bodycomp-y\nprivate_data: true\n'
    files[('me/s', 'Dataset900_BodyComp/splits_final.json')] = json.dumps([{'train': ['a'], 'val': ['b']}])
    reg.register('me/s', registry='reg', create_pr=True)
    paths, description = commits[-1]
    assert 'datasets/bodycomp-y/splits_final.json' in paths and 'its cross-validation predictions' in description


def test_private_data_leftovers(tmp_path):
    from nnunetv2.hub.upload import private_data_leftovers, private_data_problems
    v = 'Dataset900_X/tr__p__3d_fullres'
    paths = [f'{v}/fold_0/validation/summary.json', f'{v}/fold_0/validation/case_001.nii.gz',
             f'{v}/fold_0/checkpoint_final.safetensors', f'{v}/plans.json', f'{v}/dataset_fingerprint.json',
             'Dataset900_X/splits_final.json', 'preview.png', 'README.md']
    assert private_data_leftovers(paths) == sorted([f'{v}/fold_0/validation/case_001.nii.gz',
                                                    f'{v}/dataset_fingerprint.json', 'Dataset900_X/splits_final.json',
                                                    'preview.png'])
    os.makedirs(tmp_path / v / 'fold_0' / 'validation')
    (tmp_path / v / 'plans.json').write_text('{}')
    (tmp_path / v / 'fold_0' / 'validation' / 'summary.json').write_text('{"mean": {}, "num_cases": 3}')
    assert private_data_problems(str(tmp_path)) == []
    (tmp_path / v / 'fold_0' / 'validation' / 'summary.json').write_text('{"metric_per_case": []}')
    (tmp_path / 'Dataset900_X' / 'splits_final.json').write_text('[]')
    assert private_data_problems(str(tmp_path)) == [os.path.join('Dataset900_X', 'splits_final.json'),
                                                    os.path.join(v, 'fold_0', 'validation', 'summary.json') +
                                                    ' (per-case entries)']
