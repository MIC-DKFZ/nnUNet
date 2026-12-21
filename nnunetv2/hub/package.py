"""
`nnUNetv2_hub package`: turns trained models in nnUNet_results into a folder that can be uploaded as one Hugging Face
model repo.

    <output>/
        README.md, model_info.json      generated
        preview.png                     generated if the data license allows it (see preview.py)
        dataset.yaml, hub.yaml          hand-filled (written as templates on the first run)
        <DatasetName>/
            splits_final.json
            <trainer>__<plans>__<configuration>/        one folder per variant
                plans.json, dataset_fingerprint.json
                dataset.json                    the public version (metadata.public_dataset_json), also in every
                                                checkpoint's init_args
                crossval_results_folds_0_1_2_3_4/summary.json
                fold_0 ... fold_4/  checkpoint_final.safetensors, progress.png, validation/ (predictions + summary.json)
                fold_all/           checkpoint_final.safetensors, progress.png (if trained)

A variant is packaged only with a complete 5-fold cross-validation: every fold's checkpoint, validation predictions
and summary.json, and validation cases that match splits_final.json. Without that its results could not be compared
with other models of the dataset. fold_all is optional.

Exception, on request only (fold_all_only, `--fold-all-only`): models that were never cross-validated, e.g. a release
model trained on all cases. Then every variant consists of its fold_all checkpoint (and progress.png) alone: no
splits_final.json, no validation results, CV Dice None, and the cards say that there is no cross-validation.

Non-public training data (private_data, `--private-data`, or `private_data: true` in dataset.yaml): the same complete
5-fold cross-validation is required and checked. The uploader decides in dataset.yaml what comes from the cases. With
share_predictions: true everything is packaged as for public data (the preview image only with preview: allowed).
With share_predictions: false the validation predictions, splits_final.json, dataset_fingerprint.json (per-case
shapes and spacings) and the preview image are left out, and the summary.json files hold only the means per label and
the number of cases (results.without_cases); the CV Dice is computed from the full summaries before that, and the
packaged folder is checked for leftovers of earlier runs.

Left out on purpose: debug.json and absolute paths (summary.json lists the full paths of the prediction and reference
files; they are cut to file names), fold_all/validation (it predicts its own training cases), pickles, optimizer
state, checkpoint_best/latest, and everything in the training copy of dataset.json that nnU-Net does not read
(conversion notes, names of people, ...). Nothing in nnUNet_results or nnUNet_raw is changed.

Trainers that are not part of nnU-Net: hub.yaml's inference_trainer names an nnU-Net trainer that builds the same
network. The packager checks that it does (same outputs with the same weights) and writes it into the checkpoints as
their trainer_name, so plain nnU-Net loads the model; model_info.json keeps the trainer it was trained with. A model
that needs its own trainer at inference declares external_trainer instead, and users set that trainer up themselves.
"""
import importlib.metadata
import os
import shutil
from typing import List, Optional, Sequence

import torch
from batchgenerators.utilities.file_and_folder_operations import (isdir, isfile, join, load_json, maybe_mkdir_p,
                                                                  save_json, subdirs)

from nnunetv2.hub import metadata as md
from nnunetv2.hub.preview import make_preview
from nnunetv2.hub.results import case_id, pool_summaries, ranking_dice, strip_paths, without_cases
from nnunetv2.hub.weights import (half_precision_keys, outputs_identical, same_outputs, short_error,
                                  to_half_precision)
from nnunetv2.paths import nnUNet_preprocessed, nnUNet_raw, nnUNet_results
from nnunetv2.utilities.checkpoints import (assert_checkpoints_equal, find_checkpoint_file, load_checkpoint_file,
                                            load_network_weights, save_checkpoint_file)
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.utilities.file_path_utilities import convert_identifier_to_trainer_plans_config, folds_tuple_to_string
from nnunetv2.utilities.helpers import empty_cache, unwrap_network
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels

CV_FOLDS = (0, 1, 2, 3, 4)
CV_FOLDER = f'crossval_results_folds_{folds_tuple_to_string(CV_FOLDS)}'
CHECKPOINT = 'checkpoint_final.safetensors'


class PackagingError(RuntimeError):
    pass


def find_variants(dataset_results_dir: str) -> List[str]:
    """Trained variants of a dataset. Cascade stages are left out: predict never passes them a previous stage."""
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    found = []
    for d in subdirs(dataset_results_dir, join=False):
        try:
            _, _, configuration = convert_identifier_to_trainer_plans_config(d)
            plans = PlansManager(join(dataset_results_dir, d, 'plans.json'))
            if plans.get_configuration(configuration).previous_stage_name is not None:
                continue
        except Exception:
            continue
        found.append(d)
    return sorted(found)


def check_variant(variant_dir: str, splits: List[dict]) -> List[str]:
    """Everything that keeps this variant from being packaged; empty if it is complete."""
    problems = []
    for f in ('plans.json', 'dataset.json', 'dataset_fingerprint.json'):
        if not isfile(join(variant_dir, f)):
            problems.append(f'{f} missing')
    if problems:
        return problems
    file_ending = load_json(join(variant_dir, 'dataset.json'))['file_ending']
    for fold in CV_FOLDS:
        fold_dir = join(variant_dir, f'fold_{fold}')
        if find_checkpoint_file(join(fold_dir, CHECKPOINT)) is None:
            problems.append(f'fold_{fold}: no checkpoint_final')
            continue
        summary_file = join(fold_dir, 'validation', 'summary.json')
        if not isfile(summary_file):
            problems.append(f'fold_{fold}: no validation/summary.json')
            continue
        cases = [case_id(c, file_ending) for c in load_json(summary_file)['metric_per_case']]
        missing_files = [c for c in cases if not isfile(join(fold_dir, 'validation', c + file_ending))]
        if missing_files:
            problems.append(f'fold_{fold}: {len(missing_files)} validation predictions missing, '
                            f'e.g. {missing_files[0]}')
        expected = set(splits[fold]['val'])
        if set(cases) != expected:
            problems.append(f'fold_{fold}: validation cases do not match splits_final.json '
                            f'({len(set(cases) - expected)} extra, {len(expected - set(cases))} missing)')
    return problems


def check_variant_fold_all_only(variant_dir: str) -> List[str]:
    """check_variant for models without cross-validation: the JSONs and the fold_all checkpoint."""
    problems = [f'{f} missing' for f in ('plans.json', 'dataset.json', 'dataset_fingerprint.json')
                if not isfile(join(variant_dir, f))]
    if find_checkpoint_file(join(variant_dir, 'fold_all', CHECKPOINT)) is None:
        problems.append('fold_all: no checkpoint_final')
    return problems


def _copy(src: str, dst: str) -> None:
    maybe_mkdir_p(os.path.dirname(dst))
    shutil.copyfile(src, dst)


class _NetworkForChecks:
    """The network of a variant, built the way the predictor builds it, plus the shape of one input patch."""

    def __init__(self, variant_dir: str, device: torch.device, fold=0):
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        predictor = nnUNetPredictor(device=device, perform_everything_on_device=device.type == 'cuda',
                                    allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(variant_dir, use_folds=(fold,), checkpoint_name=CHECKPOINT)
        # the plain module: the predictor wraps it in torch.compile when nnUNet_compile is set
        self.network = unwrap_network(predictor.network)
        self.mirroring_axes = predictor.allowed_mirroring_axes
        channels = determine_num_input_channels(predictor.plans_manager, predictor.configuration_manager,
                                                predictor.dataset_json)
        self.input_shape = (1, channels, *predictor.configuration_manager.patch_size)
        self.patch_size = list(predictor.configuration_manager.patch_size)
        self.spacing = list(predictor.configuration_manager.spacing)
        self.num_parameters = sum(p.numel() for p in self.network.parameters())
        self.network_class = predictor.configuration_manager.network_arch_class_name.split('.')[-1]
        self.batch_size = predictor.configuration_manager.batch_size
        self.planner = predictor.plans_manager.plans.get('experiment_planner_used')


def _ships_with_nnunet(trainer: str) -> bool:
    import nnunetv2
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
    return recursive_find_python_class(join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer'), trainer,
                                       'nnunetv2.training.nnUNetTrainer', nnunetv2.__path__[0]) is not None


def _write_weights(src_ckpt: str, dst_ckpt: str, net: _NetworkForChecks, keep_fp32: bool,
                   device: torch.device, dataset_json: dict, inference_trainer: Optional[str] = None) -> dict:
    checkpoint = load_checkpoint_file(src_ckpt, map_location='cpu')
    if isinstance(checkpoint.get('init_args'), dict):  # the trainer's copy of the training dataset.json
        checkpoint['init_args']['dataset_json'] = dataset_json
    if inference_trainer:  # nnU-Net builds the network with the trainer named in the checkpoint
        checkpoint['trainer_name'] = inference_trainer
    weights = checkpoint['network_weights']
    try:
        net.network.load_state_dict(weights)
    except RuntimeError as e:
        raise PackagingError(f'{src_ckpt}: the weights do not load strictly into the network of its plans: '
                             f'{short_error(e)}')
    report = {'half_precision': False, 'reason': 'kept fp32 (--keep-fp32)'}
    if not keep_fp32:
        candidate = to_half_precision(weights, half_precision_keys(net.network, weights))
        identical, reason = outputs_identical(net.network, weights, candidate, net.input_shape, device)
        if identical:
            checkpoint['network_weights'] = candidate
            report = {'half_precision': True, 'reason': reason}
        else:
            report = {'half_precision': False, 'reason': f'kept fp32: {reason}'}
    maybe_mkdir_p(os.path.dirname(dst_ckpt))
    save_checkpoint_file(checkpoint, dst_ckpt)
    # the written file must give back exactly the weights we meant to store
    assert_checkpoints_equal(checkpoint['network_weights'], load_network_weights(dst_ckpt))
    return report


def _check_inference_trainer(variant: str, inference_trainer: str, src_ckpt: str, net: _NetworkForChecks,
                             dst: str, device: torch.device, fold=0) -> None:
    """
    The packaged variant, loaded the way users load it (its network built by inference_trainer), must compute what
    the network of the training trainer computes with the same weights.
    """
    try:
        packaged = _NetworkForChecks(dst, device, fold)
    except Exception as e:
        raise PackagingError(f'{variant}: nnU-Net cannot load the packaged model with {inference_trainer}: '
                             f'{short_error(e)}')
    weights = load_checkpoint_file(src_ckpt, map_location='cpu', keys=('network_weights',))['network_weights']
    same, reason = same_outputs(net.network, packaged.network, weights, net.input_shape, device)
    if not same:
        raise PackagingError(f'{variant}: {inference_trainer} does not build the network it was trained with '
                             f'({reason})')
    print(f'  {inference_trainer} builds the same network: {reason}')
    del packaged
    empty_cache(device)


def package(dataset: str, output_folder: str, variants: Optional[Sequence[str]] = None, keep_fp32: bool = False,
            device: Optional[torch.device] = None, fold_all_only: bool = False,
            private_data: bool = False) -> Optional[dict]:
    """
    Packages `dataset` into `output_folder`. Returns model_info, or None if the hand-filled files still need answers
    (they are written as templates, and what is missing is printed).

    fold_all_only: package only fold_all of every variant, for models without a cross-validation (see the module
    docstring). Needs no splits_final.json.
    private_data: the model was trained on non-public data (see the module docstring). Writes the dataset.yaml template
    for it; a dataset.yaml that says private_data: true has the same effect.
    """
    if fold_all_only and private_data:
        raise PackagingError('Models trained on non-public data need a complete 5-fold cross-validation; '
                             '--fold-all-only cannot be combined with --private-data.')
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    dataset_name = str(maybe_convert_to_dataset_name(dataset))  # may come back as np.str_
    results_dir = join(nnUNet_results, dataset_name)
    if not isdir(results_dir):
        raise PackagingError(f'{results_dir} does not exist')

    splits = None
    if not fold_all_only:
        splits_file = join(nnUNet_preprocessed, dataset_name, 'splits_final.json')
        if not isfile(splits_file):
            raise PackagingError(f'{splits_file} not found. Hub models need the splits their cross-validation used '
                                 f'(models without a cross-validation: fold_all_only).')
        splits = load_json(splits_file)
        if len(splits) < len(CV_FOLDS):
            raise PackagingError(f'{splits_file} has {len(splits)} folds, hub models need a 5-fold cross-validation')

    available = find_variants(results_dir)
    requested = list(variants) if variants else available
    unknown = [v for v in requested if v not in available]
    if unknown:
        raise PackagingError(f'not found in {results_dir}: {unknown}. Available: {available}')
    complete = []
    for v in requested:
        problems = check_variant_fold_all_only(join(results_dir, v)) if fold_all_only else \
            check_variant(join(results_dir, v), splits)
        if problems:
            msg = f'{v} is incomplete:\n  ' + '\n  '.join(problems)
            if variants:  # explicitly asked for
                raise PackagingError(msg)
            print(f'Skipping {msg}')
        else:
            complete.append(v)
    if not complete:
        raise PackagingError(f'{dataset_name}: no variant with ' +
                             ('a fold_all checkpoint' if fold_all_only else 'a complete 5-fold cross-validation'))

    # hand-filled files first: no point converting weights while answers are missing
    maybe_mkdir_p(output_folder)
    training_dataset_json = load_json(join(results_dir, complete[0], 'dataset.json'))
    raw_file = join(nnUNet_raw, dataset_name, 'dataset.json') if nnUNet_raw.is_set() else None
    raw_dataset_json = load_json(raw_file) if raw_file and isfile(raw_file) else None
    dataset_yaml, hub_yaml = join(output_folder, 'dataset.yaml'), join(output_folder, 'hub.yaml')
    written = []
    if not isfile(dataset_yaml):
        text = md.dataset_template(dataset_name, training_dataset_json, raw_dataset_json, private_data)
        with open(dataset_yaml, 'w', encoding='utf-8') as f:
            f.write(text)
        written.append(dataset_yaml)
    dataset_meta = md.load_yaml(dataset_yaml)
    if private_data and not dataset_meta.get('private_data'):
        raise PackagingError(f'--private-data, but {dataset_yaml} was written for public data. Add '
                             f'private_data: true and data_permission to it, or delete it to get the template for '
                             f'non-public data.')
    private_data = dataset_meta.get('private_data') is True
    if private_data and fold_all_only:
        raise PackagingError(f'{dataset_yaml} says private_data: true. Models trained on non-public data need a '
                             f'complete 5-fold cross-validation; --fold-all-only cannot be used for them.')
    # what comes from the cases (predictions, case identifiers, per-case results, splits, fingerprint) is published
    publish_cases = not private_data or dataset_meta.get('share_predictions') is True
    if private_data:
        print('Non-public data (private_data: true): ' + (
            'the cross-validation predictions, per-case results and splits are published (share_predictions: true).'
            if publish_cases else 'only the cross-validation results averaged over the cases are published, no '
            'predictions, case identifiers, splits or dataset fingerprint (share_predictions: false).'))
    if not isfile(hub_yaml):
        text = md.hub_template(dataset_name, dataset_meta.get('license'),
                               bool(dataset_meta.get('license_per_source')), complete)
        with open(hub_yaml, 'w', encoding='utf-8') as f:
            f.write(text)
        written.append(hub_yaml)
    hub_meta = md.load_yaml(hub_yaml)
    problems = md.validate_dataset_meta(dataset_meta, dataset_name, training_dataset_json) + \
        md.validate_hub_meta(hub_meta, dataset_name, complete)
    if written:
        print('Wrote templates, please fill them in:\n  ' + '\n  '.join(written))
    if problems:
        print('Not packaged yet, these answers are missing:\n  ' + '\n  '.join(problems))
        return None

    inference_trainers = hub_meta.get('inference_trainer') or {}
    for t in inference_trainers.values():
        if not _ships_with_nnunet(t):
            raise PackagingError(f'hub.yaml: inference_trainer {t} is not a trainer that is part of nnU-Net')
    public_json = md.public_dataset_json(training_dataset_json, dataset_meta)
    for v in complete[1:]:
        other = md.public_dataset_json(load_json(join(results_dir, v, 'dataset.json')), dataset_meta)
        if other != public_json:
            raise PackagingError(f'{v}: its dataset.json differs from {complete[0]} in what nnU-Net reads '
                                 f'({", ".join(md.DATASET_JSON_FUNCTIONAL_KEYS)})')

    out_dataset = join(output_folder, dataset_name)
    maybe_mkdir_p(out_dataset)
    if splits is not None and publish_cases:
        save_json(splits[:len(CV_FOLDS)], join(out_dataset, 'splits_final.json'), sort_keys=False)
    info = {'schema_version': md.SCHEMA_VERSION, 'dataset': dataset_name,
            'nnunet_version': importlib.metadata.version('nnunetv2'),
            'file_ending': training_dataset_json['file_ending'],
            'channel_names': training_dataset_json['channel_names'],
            'labels': {k: v for k, v in training_dataset_json['labels'].items()},
            'regions_class_order': training_dataset_json.get('regions_class_order'),
            'num_training_cases': sum(len(s['val']) for s in splits[:len(CV_FOLDS)]) if splits is not None else
            training_dataset_json.get('numTraining'),
            'cross_validation': not fold_all_only,
            'private_data': private_data,
            'predictions_published': publish_cases and not fold_all_only,
            'variants': {}}

    for v in complete:
        print(f'{dataset_name}: packaging {v}')
        src, dst = join(results_dir, v), join(out_dataset, v)
        for f in ('plans.json', 'dataset_fingerprint.json') if publish_cases else ('plans.json',):
            _copy(join(src, f), join(dst, f))
        save_json(public_json, join(dst, 'dataset.json'), sort_keys=False)
        file_ending = training_dataset_json['file_ending']
        summaries, pooled = [], None
        for fold in ([] if fold_all_only else CV_FOLDS):
            summary = strip_paths(load_json(join(src, f'fold_{fold}', 'validation', 'summary.json')))
            summaries.append(summary)
            if publish_cases:
                for c in summary['metric_per_case']:
                    name = case_id(c, file_ending) + file_ending
                    _copy(join(src, f'fold_{fold}', 'validation', name), join(dst, f'fold_{fold}', 'validation', name))
            maybe_mkdir_p(join(dst, f'fold_{fold}', 'validation'))
            save_json(summary if publish_cases else without_cases(summary),
                      join(dst, f'fold_{fold}', 'validation', 'summary.json'), sort_keys=True)
        if summaries:
            pooled = pool_summaries(summaries)  # CV Dice from the full summaries, before the cases are left out
            maybe_mkdir_p(join(dst, CV_FOLDER))
            save_json(pooled if publish_cases else without_cases(pooled), join(dst, CV_FOLDER, 'summary.json'),
                      sort_keys=True)

        trainer, plans, configuration = convert_identifier_to_trainer_plans_config(v)
        inference_trainer = inference_trainers.get(trainer)
        folds = ['all'] if fold_all_only else \
            list(CV_FOLDS) + (['all'] if find_checkpoint_file(join(src, 'fold_all', CHECKPOINT)) else [])
        net = _NetworkForChecks(src, device, folds[0])
        weights_reports = {}
        for fold in folds:
            src_ckpt = find_checkpoint_file(join(src, f'fold_{fold}', CHECKPOINT))
            weights_reports[str(fold)] = _write_weights(src_ckpt, join(dst, f'fold_{fold}', CHECKPOINT), net,
                                                        keep_fp32, device, public_json, inference_trainer)
            print(f'  fold_{fold}: {weights_reports[str(fold)]["reason"]}')
            if isfile(join(src, f'fold_{fold}', 'progress.png')):
                _copy(join(src, f'fold_{fold}', 'progress.png'), join(dst, f'fold_{fold}', 'progress.png'))
            if inference_trainer and fold == folds[0]:
                _check_inference_trainer(v, inference_trainer, src_ckpt, net, dst, device, fold)
        info['variants'][v] = {
            'trainer': trainer, 'inference_trainer': inference_trainer, 'plans': plans,
            'configuration': configuration,
            'folds': [str(f) for f in folds], 'has_fold_all': 'all' in folds,
            'cv_dice': ranking_dice(pooled) if pooled else None,
            'cv_dice_per_label': {k: m['Dice'] for k, m in pooled['mean'].items()} if pooled else None,
            'mirroring_axes': list(net.mirroring_axes) if net.mirroring_axes else None,
            'patch_size': net.patch_size, 'spacing': net.spacing, 'num_parameters': net.num_parameters,
            'network': net.network_class, 'batch_size': net.batch_size, 'planner': net.planner,
            'weights_half_precision': all(r['half_precision'] for r in weights_reports.values()),
        }
        del net
        empty_cache(device)

    best = max(info['variants'], key=lambda k: info['variants'][k]['cv_dice'] or -1)
    info['best_variant'] = best
    info['recommended_variant'] = hub_meta.get('recommended_variant')
    info['default_variant'] = info['recommended_variant'] or best
    save_json(info, join(output_folder, 'model_info.json'), sort_keys=False)
    info['preview'] = make_preview(output_folder)  # also records itself in model_info.json
    if info['preview'] is None:
        info.pop('preview')
    if not publish_cases:  # what the uploader chose not to publish, e.g. left over from an earlier run
        from nnunetv2.hub.upload import private_data_problems
        problems = private_data_problems(output_folder)
        if problems:
            raise PackagingError(f'{output_folder} holds what share_predictions: false leaves out, probably from an '
                                 f'earlier packaging run: {problems}. Package into a new, empty folder.')
    with open(join(output_folder, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(md.render_readme(dataset_meta, hub_meta, info))
    print(f'Packaged {dataset_name} into {output_folder}')
    return info
