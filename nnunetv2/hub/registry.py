"""
The registry: the one Hugging Face repo the hub's search, info and predict start from.

    <registry> (a dataset repo, MIC-DKFZ/nnUNet_hub unless nnUNet_hub_registry says otherwise)
        README.md
        models/<owner>__<name>.yaml     one per model: repo id and the commit it is pinned to
        datasets/<short name>/          dataset card (README.md), dataset.yaml, splits_final.json
        index.json                      generated from the above; never edited by hand

A dataset is identified by the short_name in its dataset.yaml. The first model of a dataset brings the dataset's
dataset.yaml and splits_final.json. Every further model of that dataset must use exactly these cases and splits, so
cross-validation results of all models of a dataset are comparable. A model without published splits (packaged
fold_all_only, or trained on non-public data with share_predictions: false) can only be registered as a dataset of its
own.

Official models (MIC-DKFZ) are committed directly. Everyone else opens a pull request on the registry
(create_pr=True); after merging it, a maintainer runs `nnUNetv2_hub build-index`, which regenerates index.json and
the dataset cards.
"""
import datetime
import json
import os
from typing import Dict, List, Optional, Tuple

import yaml

from nnunetv2.hub.metadata import (SHORT_NAME_RE, label_entries, label_table, label_values, model_citations,
                                   source_lines, usage_lines)
from nnunetv2.hub.results import CV_DICE_DEFINITION, cv_dice_text

DEFAULT_REGISTRY = os.environ.get('nnUNet_hub_registry', 'MIC-DKFZ/nnUNet_hub')
OFFICIAL_NAMESPACE = 'MIC-DKFZ'
REGISTRY_REPO_TYPE = 'dataset'
INDEX_SCHEMA_VERSION = 2


def model_entry_path(repo_id: str) -> str:
    return f'models/{repo_id.replace("/", "__")}.yaml'


def _api(token=None):
    from huggingface_hub import HfApi
    return HfApi(token=token)


def _download_text(repo_id: str, filename: str, revision: Optional[str] = None, repo_type: str = 'model',
                   token=None) -> str:
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(repo_id, filename, revision=revision, repo_type=repo_type, token=token),
              encoding='utf-8') as f:
        return f.read()


def _normalized_splits(splits: List[dict]) -> List[dict]:
    return [{'train': sorted(s['train']), 'val': sorted(s['val'])} for s in splits]


def _yaml_bytes(obj) -> bytes:
    return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True).encode('utf-8')


VARIANT_INDEX_KEYS = ('trainer', 'inference_trainer', 'plans', 'configuration', 'cv_dice', 'cv_dice_per_label',
                      'has_fold_all', 'mirroring_axes', 'network', 'num_parameters', 'patch_size', 'spacing',
                      'weights_half_precision')


def variant_records(info: dict) -> Dict[str, dict]:
    """What the index keeps of each variant in a model_info.json."""
    return {v: {k: d.get(k) for k in VARIANT_INDEX_KEYS} for v, d in info['variants'].items()}


def _model_record(entry: dict, token=None) -> Tuple[dict, dict]:
    """
    (everything the index needs about one registered model, its model_info.json), read from the model repo at its
    pinned commit.
    """
    repo, rev = entry['repo_id'], entry['revision']
    info = json.loads(_download_text(repo, 'model_info.json', rev, token=token))
    hub = yaml.safe_load(_download_text(repo, 'hub.yaml', rev, token=token))
    variants = variant_records(info)
    best = info['best_variant']
    return {
        'repo_id': repo, 'revision': rev, 'tier': entry['tier'], 'dataset': entry['dataset'],
        'nnunet_dataset': info['dataset'],  # the folder in the model repo
        'weights_license': hub['weights_license'],
        # papers to cite for this model besides nnU-Net and the dataset (e.g. nnU-Net Revisited for ResEnc)
        'citation': model_citations(info) + list(hub.get('citation') or []),
        'default_variant': info['default_variant'], 'best_variant': best,
        'cv_dice': info['variants'][best]['cv_dice'],
        'cross_validation': info.get('cross_validation', True),
        'private_data': bool(info.get('private_data')),  # trained and cross-validated on non-public data
        # the cross-validation predictions, per-case results and splits are in the repo
        'predictions_published': info.get('predictions_published', info.get('cross_validation', True)),
        'needs_external_trainer': bool(hub.get('external_trainer')),
        'external_trainer': hub.get('external_trainer') or None,  # url, commit, instructions
        'nnunet_version': info['nnunet_version'],
        'preview': (info.get('preview') or {}).get('file'),
        'variants': variants,
    }, info


def build_index(entries: List[dict], dataset_metas: Dict[str, dict], token=None) -> dict:
    models, dataset_infos = [], {}
    for e in entries:
        record, info = _model_record(e, token)
        models.append(record)
        dataset_infos.setdefault(record['dataset'], info)  # channel names, labels etc. of the dataset
    datasets = {}
    for name, meta in dataset_metas.items():
        ranked = sorted((m for m in models if m['dataset'] == name), key=lambda m: -(m['cv_dice'] or -1))
        info = dataset_infos.get(name, {})
        datasets[name] = {
            'short_name': name,
            'description': meta['description'], 'source': meta['source'], 'license': meta['license'],
            'license_per_source': meta.get('license_per_source') or {},
            'acknowledgement': meta.get('acknowledgement'), 'obligations': meta.get('obligations') or [],
            'private_data': bool(meta.get('private_data')), 'data_permission': meta.get('data_permission'),
            'citation': list(meta.get('citation') or []),
            'data_changes': meta['data_changes'], 'results_note': meta.get('results_note'), 'labels': meta['labels'],
            'label_values': label_values(info['labels'], info.get('regions_class_order')) if info.get('labels') else {},
            'region_based': bool(info.get('regions_class_order')),
            # region-based: the training labels each region covers, as in dataset.json (they name its CV Dice entry)
            'regions': dict(label_entries(info)) if info.get('regions_class_order') else None,
            'channel_names': info.get('channel_names'), 'file_ending': info.get('file_ending'),
            # what each channel actually is (channel_names only declares the normalization); None: not recorded
            'imaging_modality': meta.get('imaging_modality'),
            'num_training_cases': info.get('num_training_cases'),
            'models': [m['repo_id'] for m in ranked],
        }
    return {'schema_version': INDEX_SCHEMA_VERSION,
            'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            'datasets': datasets, 'models': models}


def render_dataset_card(ds: dict, models: List[dict]) -> str:
    out = [f'# {ds["short_name"]}', '', ds['description'], '']
    by_repo = {m['repo_id']: m for m in models}
    best = by_repo[ds['models'][0]] if ds['models'] else None
    if best and best.get('preview'):
        out += [f'![validation case](https://huggingface.co/{best["repo_id"]}/resolve/{best["revision"]}/'
                f'{best["preview"]})', '',
                f'*A validation case, predicted by {best["repo_id"]} in its cross-validation.*', '']
    out += ['## Use it', '']
    if ds.get('channel_names'):
        out += usage_lines(ds['short_name'], ds['channel_names'], ds['file_ending'])
    out += [f'`{ds["short_name"]}` runs the best model below.', '', '## Training data', '']
    out += source_lines(ds)
    out.append(f'- Changes made to the data: {ds["data_changes"]}')
    out += [f'- Obligation: {o}' for o in ds['obligations']]
    if ds.get('num_training_cases'):
        out.append(f'- Training cases: {ds["num_training_cases"]}')
    out += ['', '## Labels', ''] + label_table(ds['labels'], ds.get('label_values') or {},
                                                ds.get('region_based', False))
    cross_validated = any(by_repo[r].get('cross_validation', True) for r in ds['models'])
    private = ds.get('private_data')
    summary_only = private and not any(by_repo[r].get('predictions_published', True) for r in ds['models'])
    out += ['', '## Models', '',
            'Cross-validated on non-public data: only the results averaged over the cases are published, so nobody '
            'else can check or reproduce the CV Dice, and no other model can join this dataset.' if summary_only else
            'Ranked by CV Dice (below). All models of this dataset use the same splits '
            '(splits_final.json in this folder).' + (' The data is not public, so nobody else can check or reproduce '
                                                     'the CV Dice.' if private else '')
            if cross_validated or not ds['models'] else
            'Not cross-validated: the model is one network trained on all training cases (fold_all), so there is no '
            'CV Dice.', '',
            '| Model | Best variant | CV Dice | Weights license | Tier |', '| --- | --- | --- | --- | --- |']
    for repo in ds['models']:
        m = by_repo[repo]
        out.append(f'| [{repo}](https://huggingface.co/{repo}) | `{m["best_variant"]}` | {cv_dice_text(m["cv_dice"])} | '
                   f'{m["weights_license"]} | {m["tier"]} |')
    if cross_validated:
        out += ['', CV_DICE_DEFINITION + (" Per-label values are in the model repo's summary.json files; per-case "
                                          "values are not published." if summary_only else
                                          " Per-label and per-case values are in each fold's `validation/summary.json` "
                                          "in the model repos.")]
    if ds.get('results_note'):
        out += ['', f'**Note:** {ds["results_note"]}']
    if ds.get('acknowledgement'):
        out += ['', '## Acknowledgement', '', ds['acknowledgement']]
    if ds['citation']:
        out += ['', '## Citation', ''] + [f'- {c}' for c in ds['citation']]
    return '\n'.join(out) + '\n'


REGISTRY_README = """---
pretty_name: nnU-Net model hub registry
---

# nnU-Net model hub registry

The list of models the nnU-Net model hub knows. `nnUNetv2_hub search`, `info` and `predict` read `index.json` from
here. Every model is a separate model repo, pinned to a commit in `models/`. `datasets/` holds one card per dataset
with its license, labels, the splits every model of the dataset must use, and the models ranked by cross-validation
Dice.

`index.json` and the dataset cards are generated; do not edit them by hand.

## Use the hub

`pip install nnunetv2` brings the `nnUNetv2_hub` command. How to find, run and cite models:
[Use pretrained models from the model hub](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how-to/use-the-model-hub.md).

## Add your own models

If you trained nnU-Net models, on a public dataset or on your own non-public data, you can add them to the hub. They
stay in your own Hugging Face account. `nnUNetv2_hub register` opens a pull request on this registry, and the nnU-Net team reviews it. The
requirements and the steps are in
[Publish models on the model hub](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how-to/publish-models-on-the-model-hub.md).
"""


def register(repo_id: str, revision: Optional[str] = None, registry: str = DEFAULT_REGISTRY,
             create_pr: Optional[bool] = None, update_dataset: bool = False, token=None) -> str:
    """
    Adds the model repo `repo_id`, pinned to `revision` (default: its current head), to the registry. Returns the
    commit or pull request URL.

    A dataset is identified on the hub by the short_name in the model's dataset.yaml, not by its nnU-Net dataset name
    (which uploaders choose freely and which only names the folder in the model repo). A model joins a registered
    dataset only if it was trained on exactly its cases and splits; otherwise this raises, and different data needs
    its own short_name.

    update_dataset: replace the registered dataset.yaml of an already registered dataset with the model's (to
    correct or extend it). The splits must still match.
    """
    from huggingface_hub import CommitOperationAdd
    api = _api(token)
    tier = 'official' if repo_id.split('/')[0] == OFFICIAL_NAMESPACE else 'community'
    if create_pr is None:
        create_pr = tier != 'official'
    sha = api.model_info(repo_id, revision=revision).sha
    info = json.loads(_download_text(repo_id, 'model_info.json', sha, token=token))
    nnunet_dataset = info['dataset']  # the folder in the model repo
    repo_meta = yaml.safe_load(_download_text(repo_id, 'dataset.yaml', sha, token=token))
    private = bool(info.get('private_data'))
    if private != bool(repo_meta.get('private_data')):
        raise RuntimeError(f'{repo_id}: model_info.json and dataset.yaml disagree on whether the data is public '
                           f'(private_data). Package it again.')
    # packaged fold_all_only, or non-public data with share_predictions: false: no splits are published
    splits = json.loads(_download_text(repo_id, f'{nnunet_dataset}/splits_final.json', sha, token=token)) \
        if info.get('cross_validation', True) and info.get('predictions_published', True) else None
    dataset = repo_meta.get('short_name')
    if not isinstance(dataset, str) or not SHORT_NAME_RE.fullmatch(dataset):
        raise RuntimeError(f'short_name {dataset!r} in dataset.yaml of {repo_id}: use lowercase letters and digits, '
                           f'words joined by single hyphens, at most 40 characters.')

    from huggingface_hub.utils import RepositoryNotFoundError
    try:  # only create it if it does not exist: others may not create repos in the registry's namespace
        api.repo_info(registry, repo_type=REGISTRY_REPO_TYPE)
    except RepositoryNotFoundError:
        api.create_repo(registry, repo_type=REGISTRY_REPO_TYPE, private=True)
    existing = set(api.list_repo_files(registry, repo_type=REGISTRY_REPO_TYPE))
    ops = []
    if 'README.md' not in existing:
        ops.append(CommitOperationAdd('README.md', REGISTRY_README.encode('utf-8')))

    ds_dir = f'datasets/{dataset}'
    if f'{ds_dir}/dataset.yaml' in existing:
        indexed = json.loads(_download_text(registry, 'index.json', repo_type=REGISTRY_REPO_TYPE, token=token)
                             )['datasets'].get(dataset) if 'index.json' in existing else None
        if splits is None or f'{ds_dir}/splits_final.json' not in existing:
            # a dataset without published splits holds this one model only (registering it again is fine)
            if splits is not None or [r for r in (indexed or {}).get('models', []) if r != repo_id]:
                raise RuntimeError(f'{dataset} is already on the hub. A model without published splits (no '
                                   f'cross-validation, or non-public data without its predictions) can only be '
                                   f'registered as a dataset of its own, and no other model can join one: give it its '
                                   f'own short_name in dataset.yaml.')
        else:
            canonical = json.loads(_download_text(registry, f'{ds_dir}/splits_final.json',
                                                  repo_type=REGISTRY_REPO_TYPE, token=token))
            if _normalized_splits(canonical) != _normalized_splits(splits[:len(canonical)]):
                raise RuntimeError(f'{dataset} is already on the hub, and {repo_id} was not trained on its cases '
                                   f'and splits ({ds_dir}/splits_final.json in {registry}). Train on exactly those, '
                                   f'or, if your data differs from it, give it its own short_name in dataset.yaml.')
        if indexed:  # models of one dataset are ranked against each other: same inputs, same labels
            ours = {'channel_names': info['channel_names'], 'file_ending': info['file_ending'],
                    'label_values': label_values(info['labels'], info.get('regions_class_order'))}
            differ = [k for k, v in ours.items() if indexed.get(k) != v]
            if differ:
                raise RuntimeError(f'{repo_id} differs from the models of {dataset} in {", ".join(differ)} (see '
                                   f'index.json in {registry}). Models of one dataset must share them; different '
                                   f'labels or inputs need their own short_name in dataset.yaml.')
        if update_dataset:
            dataset_meta = repo_meta
            ops.append(CommitOperationAdd(f'{ds_dir}/dataset.yaml', _yaml_bytes(dataset_meta)))
        else:
            dataset_meta = yaml.safe_load(_download_text(registry, f'{ds_dir}/dataset.yaml',
                                                         repo_type=REGISTRY_REPO_TYPE, token=token))
    else:
        dataset_meta = repo_meta
        if splits is not None:
            ops.append(CommitOperationAdd(f'{ds_dir}/splits_final.json',
                                          json.dumps(splits, indent=1).encode('utf-8')))
        ops.append(CommitOperationAdd(f'{ds_dir}/dataset.yaml', _yaml_bytes(dataset_meta)))

    entry = {'schema_version': INDEX_SCHEMA_VERSION, 'repo_id': repo_id, 'revision': sha, 'dataset': dataset,
             'tier': tier, 'registered': datetime.date.today().isoformat()}
    ops.append(CommitOperationAdd(model_entry_path(repo_id), _yaml_bytes(entry)))

    if not create_pr:
        ops += _index_operations(registry, existing, {model_entry_path(repo_id): entry}, {dataset: dataset_meta},
                                 token)
    description = None
    if create_pr:  # what the maintainer reviewing the pull request has to do; the index is not part of the PR
        description = (f'Registers {repo_id} at {sha} for {dataset} ({tier}).\n\nMaintainers: check the license, the '
                       f'data changes and the model card, merge, then run `nnUNetv2_hub build-index` so that the model '
                       f'appears in index.json and in the dataset card. Until then search and predict do not see it.')
        if private:
            shared = info.get('predictions_published', True)
            description += ('\n\nTrained on non-public data: check data_permission in dataset.yaml (who allowed '
                            'publishing the model' + (', its cross-validation predictions and case identifiers)'
                                                      if shared else '), and that the repo holds no predictions, case '
                                                      'identifiers or splits.'))
    commit = api.create_commit(registry, ops, repo_type=REGISTRY_REPO_TYPE, create_pr=create_pr,
                               commit_message=f'Register {repo_id} ({dataset}) at {sha[:8]}',
                               commit_description=description)
    url = commit.pr_url if create_pr else commit.commit_url
    print(f'Registered {repo_id}@{sha[:8]}: {url}')
    return url


def _index_operations(registry: str, existing: set, new_entries: Dict[str, dict], new_datasets: Dict[str, dict],
                      token=None) -> list:
    """
    Commit operations writing index.json and every dataset card: what is registered, plus the model entries and
    dataset.yaml contents this commit writes (by path and by short name).
    """
    from huggingface_hub import CommitOperationAdd
    entries = {p: yaml.safe_load(_download_text(registry, p, repo_type=REGISTRY_REPO_TYPE, token=token))
               for p in sorted(existing) if p.startswith('models/') and p.endswith('.yaml')}
    entries.update(new_entries)
    dataset_metas = {p.split('/')[1]: yaml.safe_load(_download_text(registry, p, repo_type=REGISTRY_REPO_TYPE,
                                                                     token=token))
                     for p in sorted(existing) if p.startswith('datasets/') and p.endswith('/dataset.yaml')}
    dataset_metas.update(new_datasets)
    index = build_index(list(entries.values()), dataset_metas, token)
    ops = [CommitOperationAdd('index.json', json.dumps(index, indent=1).encode('utf-8'))]
    for name, ds in index['datasets'].items():
        ops.append(CommitOperationAdd(f'datasets/{name}/README.md',
                                      render_dataset_card(ds, index['models']).encode('utf-8')))
    return ops


def rebuild_index(registry: str = DEFAULT_REGISTRY, token=None) -> str:
    """Regenerates index.json and the dataset cards from what is registered (e.g. after merging a pull request)."""
    api = _api(token)
    existing = set(api.list_repo_files(registry, repo_type=REGISTRY_REPO_TYPE))
    ops = _index_operations(registry, existing, {}, {}, token)
    commit = api.create_commit(registry, ops, repo_type=REGISTRY_REPO_TYPE, commit_message='Rebuild index')
    print(f'Rebuilt the index: {commit.commit_url}')
    return commit.commit_url


def add_to_collection(repo_id: str, repo_type: str = 'model', title: str = 'nnU-Net Model Hub',
                      namespace: str = OFFICIAL_NAMESPACE, note: Optional[str] = None, token=None) -> str:
    """Adds a repo to the namespace's collection called `title` (created private if it does not exist)."""
    api = _api(token)
    # look it up first: every create_collection call counts against a daily creation limit, even for one that exists
    found = [c for c in api.list_collections(owner=namespace, limit=100) if c.title == title]
    if found:
        slug = found[0].slug
    else:
        slug = api.create_collection(title, namespace=namespace, private=True,
                                     description='Pretrained nnU-Net segmentation models, each with a full 5-fold '
                                                 'cross-validation. Start with the registry.').slug
    api.add_collection_item(slug, repo_id, repo_type, note=note, exists_ok=True)
    print(f'Added {repo_id} to https://huggingface.co/collections/{slug}')
    return slug
