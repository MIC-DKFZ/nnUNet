"""
Finding and running hub models: search, info, download, predict.

Everything starts from the registry's index.json (see registry.py). Model files are fetched per file into the hub
cache (`nnUNet_hub_cache`, default ~/.cache/nnunet_hub), so running fold_all downloads only fold_all. Private and
gated repos work with the token of `hf auth login`.

Which model runs (resolve): a name is looked up as
1. a dataset's short name (`msd-hippocampus`), its identity on the hub,
2. the nnU-Net dataset name an official model was trained as (`Dataset004_Hippocampus`),
3. the number of that name (`4`), as long as only one dataset has it; otherwise every candidate is listed,
4. a model repo id (`someone/some_model`), which runs that repo's recommended variant (hub.yaml) or its best one.
Community uploaders choose their nnU-Net dataset names freely, so only official ones are looked up.
A dataset runs its best model (best cross-validation Dice) in that model's best variant. --variant takes any unique
part of a variant name (`ResEncUNetL`).
Default folds: fold_all if the variant has it, else the ensemble of folds 0-4 (with a revision, from the
model_info.json of that commit). Test-time mirroring is off by default: tta=True (--tta) turns it on for models trained
with mirroring, which improves results slightly at up to 8x the compute. The best results come from folds 0-4 with
tta=True.

Loading a hub model runs no code from the model repo: weights are read only from safetensors files, and the class
names in plans.json are checked (check_network_classes) before anything they name is imported.
"""
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from nnunetv2.hub.metadata import NNUNET_CITATION
from nnunetv2.hub.registry import DEFAULT_REGISTRY, REGISTRY_REPO_TYPE
from nnunetv2.hub.results import cv_dice_text
from nnunetv2.hub.text import Layout, terminal_style

CACHE_DIR = os.environ.get('nnUNet_hub_cache', os.path.join(os.path.expanduser('~'), '.cache', 'nnunet_hub'))


def strip_ending(path: str) -> str:
    """A file name without its image file ending (.nii.gz counts as one)."""
    return path[:-7] if path.endswith('.nii.gz') else os.path.splitext(path)[0]


def provenance_file(output: str, folder: bool) -> str:
    """Where predict records what it ran: next to a single output file, or in the output folder."""
    return os.path.join(output, 'hub_provenance.json') if folder else strip_ending(output) + '_provenance.json'


class HubError(RuntimeError):
    pass


def load_index(registry: str = DEFAULT_REGISTRY) -> dict:
    from huggingface_hub import hf_hub_download
    from nnunetv2.hub.registry import INDEX_SCHEMA_VERSION
    path = hf_hub_download(registry, 'index.json', repo_type=REGISTRY_REPO_TYPE, cache_dir=CACHE_DIR,
                           **_without_progress_bar())
    with open(path, encoding='utf-8') as f:
        index = json.load(f)
    if index.get('schema_version', 1) > INDEX_SCHEMA_VERSION:
        raise HubError('The hub index is newer than this nnU-Net understands. Update nnU-Net '
                       '(pip install -U nnunetv2).')
    return index


# channel names that mean MRI (sequences like T1, T1ce, T2, FLAIR, ADC, DWI are named instead of "MRI")
MRI_CHANNEL_PREFIXES = ('mr', 't1', 't2', 'flair', 'adc', 'dwi', 'pd', 'swi', 'cine', 'dce', 'dixon', 'ssfp', 'ir')


def modality(channel_names: Sequence[str]) -> str:
    """CT, MRI, PET or other, from a model's input channel names; several joined with + (e.g. CT+PET)."""
    kinds = set()
    # 'MRA/CTA' is either; 'reg_' (registered) and 'ce' (contrast-enhanced, e.g. ceT1) do not change the modality
    for name in (n.strip().removeprefix('reg_') for c in channel_names for n in c.lower().split('/')):
        name = name[2:] if name.startswith('ce') and name != 'ce' else name
        if name.startswith('ct') or name == 'cbct':
            kinds.add('CT')
        elif name.startswith(MRI_CHANNEL_PREFIXES):
            kinds.add('MRI')
        elif name.startswith('pet'):
            kinds.add('PET')
        else:
            kinds.add('other')
    return '+'.join(sorted(kinds))


def dataset_modality(dataset: dict) -> str:
    """The modalities of a dataset's inputs, joined with + (CT+MRI): from its imaging_modality (what each channel
    actually is) when the registry has it, otherwise guessed from the channel names with modality()."""
    recorded = dataset.get('imaging_modality')
    if recorded:
        return '+'.join(sorted({m for v in recorded.values() for m in (v if isinstance(v, list) else [v])}))
    return modality(list((dataset.get('channel_names') or {}).values()))


def dice_key(definition) -> str:
    """How nnU-Net's summary.json names a label (2 -> "2") or a region of several labels ([1, 2, 3] -> "(1, 2, 3)")."""
    return str(tuple(definition)) if isinstance(definition, (list, tuple)) else str(definition)


def label_dice(dataset: dict, variant: Optional[dict]) -> dict:
    """
    CV Dice of every label of one variant, keyed like dataset['labels']; None where there is none. Region-based models
    store their regions under keys like "(1, 2, 3)": dataset['regions'] (indexes built since nnU-Net 2.9.0) maps them
    to their labels. Without it a region is looked up by its output value, which finds only single-label regions.
    """
    per_label = (variant or {}).get('cv_dice_per_label') or {}
    regions = dataset.get('regions') or {}
    return {k: per_label.get(dice_key(regions[k]) if k in regions else str(v))
            for k, v in (dataset.get('label_values') or {}).items()}


def _word_start(word: str, text: str) -> bool:
    """word occurs in text as the start of a word (case-insensitive): "ct" is in "CT" and "CTA", not in "contrast"."""
    return re.search(r'(?<![a-z0-9])' + re.escape(word.lower()), text.lower()) is not None


def _closeness(query: str, label: str) -> int:
    """0: the label is the query, 1: the query is a whole word (or words) of the label, 2: anything else."""
    query, label = query.lower().strip(), label.lower()
    if query == label:
        return 0
    return 1 if re.search(r'(?<![a-z0-9])' + re.escape(query) + r'(?![a-z0-9])', label) else 2


def _rows(index: dict) -> List[dict]:
    rows = []
    for m in index['models']:
        ds = index['datasets'][m['dataset']]
        channels = list((ds.get('channel_names') or {}).values())
        dice = label_dice(ds, (m.get('variants') or {}).get(m['best_variant']))
        rows.append({
            'model': m['repo_id'], 'dataset': m['dataset'], 'short_name': ds.get('short_name'), 'tier': m['tier'],
            'modality': dataset_modality(ds),
            'labels': list(ds['labels'].values()), 'channels': channels,
            'cv_dice': m['cv_dice'], 'best_variant': m['best_variant'],
            'weights_license': m['weights_license'], 'data_license': ds['license'],
            'needs_external_trainer': m['needs_external_trainer'],
            'private_data': bool(m.get('private_data')),
            'rank_in_dataset': ds['models'].index(m['repo_id']) + 1, 'models_in_dataset': len(ds['models']),
            'num_labels': len(ds['labels']),
            'description': ds['description'], 'source': (ds.get('source') or {}).get('name', ''),
            '_labels': [{'label': name, 'value': (ds.get('label_values') or {}).get(k), 'cv_dice': dice.get(k)}
                        for k, name in ds['labels'].items()],
        })
    return rows


def search(index: dict, text: Optional[str] = None, label: Optional[str] = None, channel: Optional[str] = None,
           license: Optional[str] = None, commercial: bool = False, modality: Optional[str] = None) -> List[dict]:
    """
    Models matching every given filter. text: words that must all occur, as the start of a word, in the short name,
    the name of the source, the description, label or channel names ("ct" finds CT and CTA, not "contrast").
    label / channel / license: substring, case-insensitive. modality: CT, MRI, PET, ... (see dataset_modality()).
    commercial: only weights licenses without NC (a hint, not legal advice).

    Every result has matched_labels: the labels that match `label` (or a word of `text`), each with its value in the
    output and its CV Dice (best variant). Best matches come first: words found in labels, names or channels before
    words found only in the description, then a label that is the query before one that contains it as a word, then
    models with fewer labels. Without text or label the order is by short name.
    """
    words = text.lower().split() if text else []
    out = []
    for r in _rows(index):
        hay = ' '.join([r['dataset'], r['short_name'] or '', r['source'], r['description'],
                        ' '.join(r['labels']), ' '.join(r['channels']), r['modality']])
        if not all(_word_start(w, hay) for w in words):
            continue
        if modality and modality.lower() not in r['modality'].lower().split('+'):
            continue
        if label and not any(label.lower() in l.lower() for l in r['labels']):
            continue
        if channel and not any(channel.lower() in c.lower() for c in r['channels']):
            continue
        if license and license.lower() not in r['weights_license'].lower():
            continue
        if commercial and '-nc' in r['weights_license'].lower():
            continue
        labels = r.pop('_labels')
        if label:
            r['matched_labels'] = [l for l in labels if label.lower() in l['label'].lower()]
        else:
            r['matched_labels'] = [l for l in labels if any(_word_start(w, l['label']) for w in words)]
        named = ' '.join(r['labels'] + r['channels'] + [r['dataset'], r['short_name'] or '', r['source'],
                                                        r['modality']])
        query = label or ' '.join(words)
        r['_order'] = (-sum(_word_start(w, named) for w in words),
                       min((_closeness(query, l['label']) for l in r['matched_labels']), default=3),
                       r['num_labels'] if r['matched_labels'] else 0,
                       r['short_name'] or r['dataset'], r['rank_in_dataset'])
        out.append(r)
    out.sort(key=lambda r: r['_order'])
    for r in out:
        del r['_order']
    return out


def _dataset_number(dataset_name: str) -> Optional[int]:
    m = re.match(r'Dataset(\d+)_', dataset_name)
    return int(m.group(1)) if m else None


def _dataset_list(index: dict, names: Sequence[str]) -> str:
    """One line per dataset: short name, the nnU-Net dataset names of its official models, source."""
    trained_as = {}
    for m in index['models']:
        if m['tier'] == 'official':
            trained_as.setdefault(m['dataset'], set()).add(m['nnunet_dataset'])
    return '\n'.join(f'  {n:30s} {", ".join(sorted(trained_as.get(n, ()))) or "-":45s} '
                     f'{index["datasets"][n]["source"].get("name", "")}' for n in sorted(names))


def match_variant(record: dict, variant: str) -> str:
    """A variant given exactly or as a unique, case-insensitive part of its name."""
    if variant in record['variants']:
        return variant
    hits = [v for v in record['variants'] if variant.lower() in v.lower()]
    if len(hits) == 1:
        return hits[0]
    what = 'matches several variants' if hits else 'matches no variant'
    raise HubError(f'{variant!r} {what} of {record["repo_id"]}. Variants: {sorted(record["variants"])}')


def resolve(index: dict, name: str, variant: Optional[str] = None, revision: Optional[str] = None
            ) -> Tuple[dict, str]:
    """
    (model record, variant) for a dataset short name, dataset name, dataset number or model repo id. revision: another
    commit of the model repo; the record then describes that commit, and without `variant` the variant chosen today
    runs if that commit has it, else the commit's default.
    """
    record, chosen = _resolve(index, name, variant)
    if revision and revision != record['revision']:
        record = at_revision(record, revision)
        chosen = match_variant(record, variant) if variant else \
            chosen if chosen in record['variants'] else record['default_variant']
    return record, chosen


def _model_info(repo_id: str, revision: str) -> dict:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    try:
        path = hf_hub_download(repo_id, 'model_info.json', revision=revision, cache_dir=CACHE_DIR)
    except EntryNotFoundError:
        raise HubError(f'{repo_id}@{revision} has no model_info.json, so it is not a complete hub model. '
                       f'`nnUNetv2_hub info` shows the registered revision.')
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def at_revision(record: dict, revision: str) -> dict:
    """The index record of a model as of another commit of its repo (variants, folds, mirroring from that commit)."""
    from nnunetv2.hub.registry import variant_records
    info = _model_info(record['repo_id'], revision)
    return dict(record, revision=revision, nnunet_dataset=info['dataset'], variants=variant_records(info),
                best_variant=info['best_variant'], default_variant=info['default_variant'],
                nnunet_version=info['nnunet_version'])


def _resolve(index: dict, name: str, variant: Optional[str] = None) -> Tuple[dict, str]:
    by_repo = {m['repo_id']: m for m in index['models']}
    datasets = index['datasets']
    name = str(name).strip()
    if '/' in name:
        if name not in by_repo:
            raise HubError(f'{name} is not in the registry. `nnUNetv2_hub search` lists the available models.')
        record = by_repo[name]
        return record, match_variant(record, variant) if variant else record['default_variant']

    key = name.lower()
    hits = [n for n, d in datasets.items() if d['short_name'] == key]
    # official models also answer to the nnU-Net dataset name and number they were trained as (community uploaders
    # choose those freely, so theirs can collide)
    official = [m for m in index['models'] if m['tier'] == 'official']
    if not hits:
        hits = sorted({m['dataset'] for m in official if m['nnunet_dataset'].lower() == key})
    if not hits and re.fullmatch(r'(dataset)?\d+', key):
        number = int(key.removeprefix('dataset'))
        hits = sorted({m['dataset'] for m in official if _dataset_number(m['nnunet_dataset']) == number})
        if len(hits) > 1:
            raise HubError(f'Dataset number {number} is ambiguous in the hub. Use a short name (short name, nnU-Net '
                           f'dataset, source):\n{_dataset_list(index, hits)}')
    if not hits:
        raise HubError(f'No dataset or model called {name!r}. Known datasets (short name, nnU-Net dataset of the '
                       f'official models, source):\n{_dataset_list(index, datasets)}')
    record = by_repo[datasets[hits[0]]['models'][0]]
    return record, match_variant(record, variant) if variant else record['best_variant']


def default_folds(record: dict, variant: str) -> Tuple[Union[int, str], ...]:
    return ('all',) if record['variants'][variant]['has_fold_all'] else (0, 1, 2, 3, 4)


def _download_takes_tqdm_class() -> bool:
    """hf_hub_download(tqdm_class=...) exists from huggingface_hub 1 on."""
    import inspect
    from huggingface_hub import hf_hub_download
    return 'tqdm_class' in inspect.signature(hf_hub_download).parameters


def _without_progress_bar() -> dict:
    """hf_hub_download arguments that hide its progress bar, for small files (huggingface_hub >= 1)."""
    if not _download_takes_tqdm_class():
        return {}
    from huggingface_hub.utils import tqdm as hf_tqdm

    class Hidden(hf_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs['disable'] = True
            super().__init__(*args, **kwargs)
    return {'tqdm_class': Hidden}


def _forwarding_tqdm(bar):
    """
    A tqdm class for hf_hub_download(tqdm_class=...) that shows nothing itself and moves `bar` by the bytes of each
    file, so several files share one bar. A file counts as far as the larger of the bytes written and, for Xet
    downloads, the bytes received (written bytes come in large steps), at most its size.
    """
    import threading
    from huggingface_hub.utils import tqdm as hf_tqdm
    lock = threading.Lock()

    class ForwardingTqdm(hf_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs['disable'] = True
            super().__init__(*args, **kwargs)
            self._written = self._received = self._shown = 0
            self._advance(written=kwargs.get('initial') or 0)  # bytes of a resumed download

        def _advance(self, written=0, received=0):
            with lock:
                self._written += written
                self._received += received
                done = max(self._written, self._received)
                if self.total:
                    done = min(done, self.total)
                bar.update(done - self._shown)
                self._shown = done

        def update(self, n=1):
            self._advance(written=n or 0)

        def update_transfer(self, n=1):  # its presence makes Xet report through this bar only, not a second one
            self._advance(received=n or 0)

        def set_transfer_postfix_str(self, *args, **kwargs):
            pass

    return ForwardingTqdm


def _fetch(repo_id: str, revision: str, paths: Sequence[str], local_dir: Optional[str] = None) -> str:
    """
    Downloads those of `paths` that exist in the repo at `revision` (a commit) and returns the snapshot folder.
    Progress is shown in bytes, not in files: with huggingface_hub >= 1 as one bar over all files still missing,
    before that as one bar per file, which for Xet downloads moves only in steps of about 64 MB (all that older
    versions report). Like every huggingface_hub bar, it shows only on a terminal and not with
    HF_HUB_DISABLE_PROGRESS_BARS. Offline, or if the repo cannot be listed, this falls back to snapshot_download, which
    serves the cache.
    """
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download, try_to_load_from_cache
    from huggingface_hub.utils import tqdm as hf_tqdm
    cache_dir = None if local_dir else CACHE_DIR
    try:
        files = {f.path: f.size for f in HfApi().get_paths_info(repo_id, list(paths), revision=revision)
                 if getattr(f, 'size', None) is not None}  # folders have no size
    except Exception:
        files = {}
    if not files:
        return snapshot_download(repo_id, revision=revision, allow_patterns=list(paths), cache_dir=cache_dir,
                                 local_dir=local_dir)

    def present(path):
        if local_dir:
            target = os.path.join(local_dir, path)
            return os.path.isfile(target) and os.path.getsize(target) == files[path]
        return isinstance(try_to_load_from_cache(repo_id, path, cache_dir=cache_dir, revision=revision), str)

    missing = sum(size for path, size in files.items() if not present(path))
    bar, extra = None, {}
    if missing and _download_takes_tqdm_class():
        bar = hf_tqdm(total=missing, unit='B', unit_scale=True, desc=f'Downloading {repo_id}', name='nnunetv2.hub',
                      disable=None)  # None: only on a terminal
        extra = {'tqdm_class': _forwarding_tqdm(bar)}
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            got = list(pool.map(lambda p: (p, hf_hub_download(repo_id, p, revision=revision, cache_dir=cache_dir,
                                                               local_dir=local_dir, **extra)), files))
    finally:
        if bar is not None:
            bar.close()
    if local_dir:
        return os.path.realpath(local_dir)
    path, file = got[0]
    return file[:-len(path)].rstrip('/\\')


def download(record: dict, variant: str, folds: Sequence[Union[int, str]], local_dir: Optional[str] = None) -> str:
    """
    Fetches what predicting with `folds` of `variant` needs, at the record's revision, and checks it is safe to load
    (safetensors weights, allowed network classes). Returns the variant folder.
    """
    dataset = record['nnunet_dataset']  # the folder in the model repo
    base = f'{dataset}/{variant}'
    patterns = [f'{base}/plans.json', f'{base}/dataset.json', f'{base}/dataset_fingerprint.json',
                'model_info.json', 'hub.yaml', 'dataset.yaml', 'README.md']
    patterns += [f'{base}/fold_{f}/checkpoint_final.safetensors' for f in folds]
    root = _fetch(record['repo_id'], record['revision'], patterns, local_dir)
    model_dir = os.path.join(root, dataset, variant)
    # with the .safetensors file present, nnU-Net never falls back to a pickled .pth of the same name
    missing = [str(f) for f in folds
               if not os.path.isfile(os.path.join(model_dir, f'fold_{f}', 'checkpoint_final.safetensors'))]
    if missing:
        raise HubError(f'{record["repo_id"]}@{record["revision"][:8]} has no checkpoint_final.safetensors for '
                       f'{variant} fold(s) {", ".join(missing)}. Hub models load weights only from safetensors.')
    with open(os.path.join(model_dir, 'plans.json'), encoding='utf-8') as f:
        check_network_classes(json.load(f))
    return model_dir


# What plans.json may name for building a network: nnunetv2.utilities.get_network_from_plans imports these strings
# with pydoc.locate. The network class comes from dynamic_network_architectures, the classes among its arguments
# (conv_op, norm_op, nonlin, blocks, ...) from torch.nn or dynamic_network_architectures.
_CLASS_PATH = re.compile(r'[A-Za-z_]\w*(\.[A-Za-z_]\w*)+')
_NETWORK_PACKAGES = ('dynamic_network_architectures',)
_ARGUMENT_PACKAGES = ('torch.nn', 'dynamic_network_architectures')


def _allowed_class(path, packages: Tuple[str, ...], network: bool) -> bool:
    import pydoc
    import torch
    in_package = lambda name: any(name == p or name.startswith(p + '.') for p in packages)
    if not isinstance(path, str) or not _CLASS_PATH.fullmatch(path) or not in_package(path):
        return False
    # importing below these packages runs only their own code. The object found must itself be defined there: a
    # path can also reach other objects through the modules those packages import (torch.nn.modules.module.os.system)
    obj = pydoc.locate(path)
    if obj is None:  # moved classes: get_network_from_plans then searches dynamic_network_architectures by name
        return network
    return isinstance(obj, type) and in_package(obj.__module__) and (not network or issubclass(obj, torch.nn.Module))


def check_network_classes(plans: dict) -> None:
    """Raises HubError if plans.json names a class to build a network from that hub models may not use."""
    bad = []
    for name, configuration in plans.get('configurations', {}).items():
        arch = configuration.get('architecture')
        if arch is None:  # old plans format: ConfigurationManager maps it to fixed classes
            continue
        if not _allowed_class(arch.get('network_class_name'), _NETWORK_PACKAGES, network=True):
            bad.append(f'{name}: network_class_name {arch.get("network_class_name")!r}')
        kwargs = arch.get('arch_kwargs') or {}
        for key in arch.get('_kw_requires_import') or []:
            values = kwargs.get(key)
            for v in values if isinstance(values, (list, tuple)) else [values]:
                if v is not None and not _allowed_class(v, _ARGUMENT_PACKAGES, network=False):
                    bad.append(f'{name}: {key} {v!r}')
    if bad:
        raise HubError('plans.json names classes that hub models may not import (the network must come from '
                       'dynamic_network_architectures, its building blocks from torch.nn or '
                       'dynamic_network_architectures):\n  ' + '\n  '.join(bad))


def trainer_available(trainer: str) -> bool:
    """Whether nnU-Net finds this trainer here (in nnU-Net, or in nnUNet_extTrainer)."""
    from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
    try:
        recursive_find_trainer_class_by_name(trainer)
        return True
    except RuntimeError:
        return False


def check_trainer(index: dict, record: dict, variant: str) -> None:
    """Raises HubError, saying what to do, if the trainer that builds this variant's network is missing here."""
    v = record['variants'][variant]
    trainer = v.get('inference_trainer') or v['trainer']
    if trainer_available(trainer):
        return
    if not record['needs_external_trainer']:
        raise HubError(f'{record["repo_id"]} needs the trainer {trainer}, which your nnU-Net does not have. The model '
                       f'was packaged with nnU-Net {record["nnunet_version"]}; update nnU-Net to that version or '
                       f'newer.')
    ext = record.get('external_trainer') or {}
    msg = [f'{record["repo_id"]} needs the trainer {trainer}, which is not part of nnU-Net. Set it up yourself and '
           f'point nnUNet_extTrainer to the folder that holds it (running non-official code is at your own risk):']
    msg += [f'  code: {ext["url"]} at commit {ext["commit"]}', f'  setup: {ext["instructions"]}'] if ext else \
        [f'  see the model card: https://huggingface.co/{record["repo_id"]}']
    by_repo = {m['repo_id']: m for m in index['models']}
    others = [by_repo[r] for r in index['datasets'][record['dataset']]['models']
              if not by_repo[r]['needs_external_trainer']]
    if others:
        msg.append(f'The best model of {record["dataset"]} that runs without it: {others[0]["repo_id"]} '
                   f'(CV Dice {cv_dice_text(others[0]["cv_dice"])}).')
    raise HubError('\n'.join(msg))


def check_outputs(cases: Sequence[Sequence[str]], outputs: Sequence[str]) -> None:
    """
    Raises HubError if an output file is one of the input files, or if two cases would be written to the same file.
    Single-channel inputs need no _0000 suffix and outputs are named after the case, so `-i ct.nii.gz -o .` would
    otherwise replace the image with its segmentation.
    """
    inputs = {os.path.realpath(f) for case in cases for f in case}
    seen = set()
    for o in outputs:
        r = os.path.realpath(o)
        if r in inputs:
            raise HubError(f'{o} is an input image and would be overwritten by the segmentation. Write the output '
                           f'to another folder or file name (-o).')
        if r in seen:
            raise HubError(f'two cases would be written to {o}')
        seen.add(r)


def plan_cases(inputs: Sequence[str], output: str, num_channels: int, file_ending: str
               ) -> Tuple[List[List[str]], List[str], Optional[str]]:
    """
    (input files per case, output path per case without file ending, the single output file or None).

    inputs: one folder, or files. Single-channel models take any files with the model's file ending (a _0000 suffix
    is optional). Multi-channel models take one case as one file per channel, in channel order, or a folder in
    nnU-Net's naming (CASE_0000.nii.gz, CASE_0001.nii.gz, ...).
    output: a file name ending in the model's file ending (one case only), or a folder.
    """
    inputs = [os.path.abspath(i) for i in inputs]
    single_output = output if output.endswith(file_ending) else None
    if len(inputs) == 1 and os.path.isdir(inputs[0]):
        folder = inputs[0]
        files = sorted(f for f in os.listdir(folder) if f.endswith(file_ending))
        if not files:
            raise HubError(f'{folder} holds no {file_ending} files')
        if num_channels == 1:
            names = [re.sub(r'_0000$', '', f[:-len(file_ending)]) for f in files]
            if len(set(names)) != len(names):
                raise HubError(f'{folder}: two files map to the same case name (with and without _0000)')
            cases = [[os.path.join(folder, f)] for f in files]
        else:
            by_case = {}
            for f in files:
                m = re.fullmatch(r'(.+)_(\d{4})' + re.escape(file_ending), f)
                if m is None:
                    raise HubError(f'{f}: this model has {num_channels} input channels, so files in a folder need '
                                   f'nnU-Net\'s naming CASE_0000{file_ending} ... '
                                   f'CASE_{num_channels - 1:04d}{file_ending}')
                by_case.setdefault(m.group(1), {})[int(m.group(2))] = os.path.join(folder, f)
            bad = [c for c, ch in by_case.items() if sorted(ch) != list(range(num_channels))]
            if bad:
                raise HubError(f'{len(bad)} cases do not have exactly the channels 0-{num_channels - 1}, e.g. {bad[0]}')
            names = sorted(by_case)
            cases = [[by_case[c][i] for i in range(num_channels)] for c in names]
    else:
        missing = [i for i in inputs if not os.path.isfile(i)]
        if missing:
            raise HubError(f'not found: {missing}')
        wrong = [i for i in inputs if not i.endswith(file_ending)]
        if wrong:
            raise HubError(f'this model reads {file_ending} files, got {wrong}')
        base = lambda f: re.sub(r'_0000$', '', os.path.basename(f)[:-len(file_ending)])
        if num_channels == 1:
            cases, names = [[i] for i in inputs], [base(i) for i in inputs]
        elif len(inputs) == num_channels:
            cases, names = [list(inputs)], [base(inputs[0])]
        else:
            raise HubError(f'this model has {num_channels} input channels: give one file per channel, in channel '
                           f'order (`nnUNetv2_hub info` lists them), or a folder in nnU-Net\'s naming')
    if single_output is not None:
        if len(cases) != 1:
            raise HubError(f'-o {output} is a single file, but there are {len(cases)} cases. Give a folder.')
        check_outputs(cases, [single_output])
        return cases, [single_output[:-len(file_ending)]], single_output
    truncs = [os.path.join(output, n) for n in names]
    check_outputs(cases, [t + file_ending for t in truncs])
    return cases, truncs, None


def citations(record: dict, dataset: dict, streaming: bool) -> List[str]:
    """What to cite when using a model: nnU-Net, streaming inference if used, the model's and the dataset's papers."""
    streaming_citation = []
    if streaming:  # imported here: the streaming predictor brings torch
        from nnunetv2.inference.predict_streaming import STREAMING_CITATION
        streaming_citation = [STREAMING_CITATION]
    out = [NNUNET_CITATION] + streaming_citation + list(record.get('citation') or []) + \
        list(dataset.get('citation') or [])
    return list(dict.fromkeys(out))


def choose_backend(model_dir: str, configuration: str, classic: bool = False) -> Tuple[str, str]:
    """
    ('streaming' | 'classic', why). Streaming (nnUNetPredictorStreaming) is the default: it never holds the full
    probability volume, keeps its weights and worker pools between calls and is as fast or faster. It is used when it
    reproduces the resampling of the plans; otherwise (e.g. cubic probability resampling) nnUNetPredictor runs, which
    is also what classic=True asks for. The two agree up to floating-point rounding at label boundaries; only the
    classic predictor reproduces the uploaded cross-validation predictions bit for bit.
    """
    if classic:
        return 'classic', 'requested'
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.inference.predict_streaming import separate_z_rule
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    cm = PlansManager(load_json(os.path.join(model_dir, 'plans.json'))).get_configuration(configuration)
    fn = cm.resampling_fn_probabilities
    if separate_z_rule(fn)[0]:
        return 'streaming', 'reproduces the resampling of the plans'
    name = getattr(getattr(fn, 'func', fn), '__name__', str(fn))
    return 'classic', f'streaming cannot reproduce the probability resampling of the plans ({name})'


def _is_nibabel_image(x) -> bool:
    return type(x).__module__.startswith('nibabel') and hasattr(x, 'affine')


def _is_sitk_image(x) -> bool:
    return type(x).__module__.startswith('SimpleITK') and hasattr(x, 'GetSpacing')


class HubModel:
    """
    A hub model, loaded once and kept: the network is built and the weights are loaded when it is created, and every
    predict call reuses them (and, for batches, the worker pools). Use it as a context manager or call close().

        with load('msd-hippocampus') as model:
            seg = model.predict('scan.nii.gz')                   # numpy label map, in the axis order of the reader
            model.predict('scan2.nii.gz', output='seg2.nii.gz')  # written to a file
            seg_img = model.predict(nibabel_image)               # in-memory images give back an image of their kind
            model.predict(array, spacing=(1, 1, 1))              # (c, x, y, z) or, single channel, (x, y, z)
            model.predict_batch(['a.nii.gz', 'b.nii.gz'], outputs=['a_seg.nii.gz', 'b_seg.nii.gz'])

    Arguments as for `nnUNetv2_hub predict`; see resolve() for names and choose_backend() for the predictor.
    quiet (default): nnU-Net's predictors print nothing (no case names, notes or progress bars of their own).
    prefetch: one case (a file, or one file per channel) to start loading and preprocessing as soon as the model files
    are there, while the network is built; predict_batch of exactly this one case uses it (streaming predictor only).
    """

    def __init__(self, name: str, variant: Optional[str] = None, folds: Optional[Sequence[Union[int, str]]] = None,
                 device: Optional[str] = None, tta: bool = False, step_size: float = 0.5,
                 revision: Optional[str] = None, classic: bool = False, quiet: bool = True,
                 num_processes_preprocessing: int = 3, num_processes_export: int = 3,
                 registry: str = DEFAULT_REGISTRY, prefetch=None):
        import torch
        self.index = load_index(registry)
        self.record, self.variant = resolve(self.index, name, variant, revision)
        self.dataset = self.index['datasets'][self.record['dataset']]
        check_trainer(self.index, self.record, self.variant)
        if self.record['needs_external_trainer']:
            print(f'WARNING: {self.record["repo_id"]} runs a trainer that is not part of nnU-Net, from your own setup '
                  f'(nnUNet_extTrainer). Running non-official code is at your own risk.', file=sys.stderr)
        self.folds = tuple(folds) if folds else default_folds(self.record, self.variant)
        self.tta = bool(self.record['variants'][self.variant]['mirroring_axes']) and tta
        if tta and not self.tta:
            print(f'NOTE: {self.variant} was trained without mirroring, so it runs without test-time mirroring.',
                  file=sys.stderr)
        self.step_size = step_size
        self.revision = self.record['revision']
        self.file_ending = self.dataset['file_ending']
        self.num_channels = len(self.dataset['channel_names'])
        self.model_dir = download(self.record, self.variant, self.folds)
        configuration = self.record['variants'][self.variant]['configuration']
        self.backend, self.backend_reason = choose_backend(self.model_dir, configuration, classic)
        self._prefetched = None
        if prefetch is not None and self.backend == 'streaming':
            from nnunetv2.inference.predict_streaming import preprocess_single_case_in_background
            files = self._files(prefetch)
            self._prefetched = (files, preprocess_single_case_in_background(files, self.model_dir, configuration))

        self.device = dev = torch.device(device) if device else default_device()
        self.quiet = quiet
        common = dict(tile_step_size=step_size, use_mirroring=self.tta, device=dev,
                      perform_everything_on_device=dev.type == 'cuda', verbose=False, allow_tqdm=not quiet)
        if self.backend == 'streaming':
            from nnunetv2.inference.predict_streaming import nnUNetPredictorStreaming
            self.predictor = nnUNetPredictorStreaming(quiet=quiet,
                                                      num_processes_preprocessing=num_processes_preprocessing,
                                                      num_processes_export=num_processes_export, **common)
        else:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
            self.predictor = nnUNetPredictor(**common)
        self.num_processes_preprocessing = num_processes_preprocessing
        self.num_processes_export = num_processes_export
        with self._predictor_output():
            self.predictor.initialize_from_trained_model_folder(self.model_dir, use_folds=self.folds)
        self.reader = self.predictor.plans_manager.image_reader_writer_class()

    # ------------------------------------------------------------------------------------------------------------------
    def describe(self, bold: bool = False, width: int = 100, cite: bool = True) -> str:
        """What runs: model, variant, settings, licenses and (cite) what to cite, wrapped to `width`."""
        r, ds, t = self.record, self.dataset, Layout(width, bold)
        cv_dice = f'{cv_dice_text(r["variants"][self.variant]["cv_dice"])}  (pooled 5-fold cross-validation' \
            f'{" on non-public data" if r.get("private_data") else ""})' if r.get('cross_validation', True) else \
            'n/a  (no cross-validation: one network trained on all cases)'
        lines = [t.wrap(f'{r["repo_id"]}  @{self.revision[:8]}  ({r["tier"]})', '', '  ', strong=len(r['repo_id'])),
                 t.field('dataset', r['dataset']),
                 t.field('variant', self.variant),
                 t.field('CV Dice', cv_dice),
                 t.field('folds', ', '.join(map(str, self.folds))),
                 t.field('mirroring', 'on' if self.tta else 'off'),
                 t.field('predictor', f'{self.backend}  ({self.backend_reason})'),
                 t.field('device', self.device),
                 t.field('license', f'weights {r["weights_license"]}, data {ds["license"]}')]
        if ds.get('acknowledgement'):
            lines.append(t.field('required', f'acknowledgement: {ds["acknowledgement"]}'))
        if cite:
            lines += ['', self.citation_text(bold, width)]
        return '\n'.join(lines)

    def citation_text(self, bold: bool = False, width: int = 100) -> str:
        t = Layout(width, bold)
        return '\n'.join([t.heading('Please cite', f'(model card: https://huggingface.co/{self.record["repo_id"]})')] +
                         [t.wrap(c, '  - ', '    ') for c in citations(self.record, self.dataset,
                                                                       streaming=self.backend == 'streaming')])

    def _predictor_output(self):
        """While the predictor runs: with quiet, what it prints to stdout (case names, compile notes) is dropped."""
        import contextlib
        import io
        return contextlib.redirect_stdout(io.StringIO()) if self.quiet else contextlib.nullcontext()

    def provenance(self) -> dict:
        import importlib.metadata
        citation = citations(self.record, self.dataset, streaming=self.backend == 'streaming') + \
            [f'https://huggingface.co/{self.record["repo_id"]}']
        labels = {str(v): self.dataset['labels'].get(k, k) for k, v in (self.dataset.get('label_values') or {}).items()}
        return {'model': self.record['repo_id'], 'revision': self.revision, 'variant': self.variant,
                'folds': [str(f) for f in self.folds], 'test_time_mirroring': self.tta, 'step_size': self.step_size,
                'predictor': self.backend, 'labels': labels, 'weights_license': self.record['weights_license'],
                'data_license': self.dataset['license'], 'nnunet_version': importlib.metadata.version('nnunetv2'),
                'citation': citation}

    def close(self):
        self._prefetched = None
        if hasattr(self.predictor, 'close'):
            self.predictor.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------------------------------------------------------
    def _files(self, case) -> List[str]:
        files = [str(case)] if isinstance(case, (str, os.PathLike)) else [str(c) for c in case]
        if len(files) != self.num_channels:
            raise HubError(f'this model takes {self.num_channels} channels '
                           f'({", ".join(self.dataset["channel_names"].values())}), got {len(files)} file(s)')
        for f in files:
            if not os.path.isfile(f):
                raise HubError(f'not found: {f}')
            if not f.endswith(self.file_ending):
                raise HubError(f'this model reads {self.file_ending} files, got {f}')
        return files

    def _output_truncated(self, output) -> Optional[str]:
        if output is None:
            return None
        output = str(output)
        if not output.endswith(self.file_ending):
            raise HubError(f'output must end with {self.file_ending}, got {output}')
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        return output[:-len(self.file_ending)]

    def _in_memory(self, image, spacing):
        """(image array, properties, function turning the segmentation into the input's kind, cleanup function)"""
        items = list(image) if isinstance(image, (list, tuple)) else [image]
        nothing = lambda: None
        if all(_is_nibabel_image(i) for i in items) and hasattr(self.reader, 'read_nibabel_images'):
            img, props = self.reader.read_nibabel_images(items)
            return img, props, lambda seg: self.reader.seg_to_nibabel(seg, props), nothing
        if all(_is_sitk_image(i) for i in items) and hasattr(self.reader, 'read_sitk_images'):
            img, props = self.reader.read_sitk_images(items)
            return img, props, lambda seg: self.reader.seg_to_sitk(seg, props), nothing
        if all(_is_nibabel_image(i) for i in items) or all(_is_sitk_image(i) for i in items):
            return self._via_files(items, _is_nibabel_image(items[0]))
        if isinstance(image, np.ndarray):
            if spacing is None:
                raise HubError('a numpy array needs spacing=...')
            arr = image[None] if image.ndim == len(spacing) and self.num_channels == 1 else image
            if arr.ndim != len(spacing) + 1 or arr.shape[0] != self.num_channels:
                raise HubError(f'expected an array of shape (channels={self.num_channels}, *spatial), '
                               f'got {image.shape}')
            return arr.astype(np.float32, copy=False), {'spacing': list(spacing)}, lambda seg: seg, nothing
        raise HubError(f'cannot predict {type(image).__name__}: give a file name, a list of files (one per channel), '
                       f'a numpy array with spacing=..., or nibabel / SimpleITK images')

    def _via_files(self, items, nibabel_images: bool):
        """In-memory images of the kind the model's reader does not read directly: through temporary NIfTI files."""
        if self.file_ending not in ('.nii.gz', '.nii'):
            raise HubError(f'this model reads {self.file_ending} files; pass file names')
        if len(items) != self.num_channels:
            raise HubError(f'this model takes {self.num_channels} channels, got {len(items)} image(s)')
        tmp = tempfile.mkdtemp(prefix='nnunet_hub_')
        paths = [os.path.join(tmp, f'in_{i}.nii') for i in range(len(items))]  # uncompressed: much faster
        if nibabel_images:
            import nibabel
            for item, p in zip(items, paths):
                nibabel.save(item, p)
        else:
            import SimpleITK as sitk
            for item, p in zip(items, paths):
                sitk.WriteImage(item, p)
        img, props = self.reader.read_images(paths)

        def back(seg):
            out = os.path.join(tmp, 'seg.nii')
            self.reader.write_seg(seg, out, props)
            if nibabel_images:
                import nibabel
                loaded = nibabel.load(out)
                # a copy in memory, not a memory map of the temporary file (which is deleted)
                return nibabel.Nifti1Image(np.array(loaded.dataobj, dtype=seg.dtype), loaded.affine, loaded.header)
            import SimpleITK as sitk
            return sitk.ReadImage(out)
        return img, props, back, lambda: shutil.rmtree(tmp, ignore_errors=True)

    def predict(self, image, output: Optional[str] = None, spacing: Optional[Sequence[float]] = None,
                save_probabilities: bool = False):
        """
        One case. Returns the segmentation (a numpy array; an image of the input's kind for nibabel / SimpleITK
        inputs), or the output file name if `output` is given. save_probabilities needs `output` and writes the
        probabilities next to it (.b2nd for the streaming predictor, .npz for the classic one).
        """
        trunc = self._output_truncated(output)
        if save_probabilities and trunc is None:
            raise HubError('save_probabilities needs an output file')
        if isinstance(image, (str, os.PathLike)) or (isinstance(image, (list, tuple)) and image
                                                       and all(isinstance(i, (str, os.PathLike)) for i in image)):
            files = self._files(image)
            if trunc is not None:
                check_outputs([files], [output])
            with self._predictor_output():
                if self.backend == 'streaming':
                    seg = self.predictor.predict_single_case_streaming(files, output=trunc,
                                                                       save_probabilities=save_probabilities)
                else:
                    img, props = self.reader.read_images(files)
                    seg = self.predictor.predict_single_npy_array(img, props, None, trunc, save_probabilities)
            return output if trunc is not None else seg
        img, props, back, cleanup = self._in_memory(image, spacing)
        try:
            with self._predictor_output():
                if self.backend == 'streaming':
                    seg = self.predictor.predict_single_npy_array_streaming(img, props, trunc,
                                                                            save_probabilities=save_probabilities)
                else:
                    seg = self.predictor.predict_single_npy_array(img, props, None, trunc, save_probabilities)
            return output if trunc is not None else back(seg)
        finally:
            cleanup()

    def predict_batch(self, cases: Sequence, outputs: Optional[Sequence[str]] = None,
                      save_probabilities: bool = False, progress: bool = False) -> list:
        """
        Several cases (each a file name, or a list of files for multi-channel models), with preprocessing, prediction
        and export overlapping. Returns the output file names, or the segmentations if `outputs` is None. progress:
        one line per finished case on stderr (case number, seconds since the start, output file).
        """
        lists = [self._files(c) for c in cases]
        if outputs is not None and len(outputs) != len(lists):
            raise HubError(f'{len(lists)} cases but {len(outputs)} outputs')
        if outputs is not None:
            check_outputs(lists, [str(o) for o in outputs])
        truncs = [self._output_truncated(o) for o in outputs] if outputs is not None else None
        if save_probabilities and truncs is None:
            raise HubError('save_probabilities needs outputs')
        report = _progress_table([os.path.basename(f) for f in outputs or [c[0] for c in lists]]) if progress else None
        if self.backend == 'streaming':
            prefetched, self._prefetched = self._prefetched, None
            with self._predictor_output():
                if prefetched is not None and lists == [prefetched[0]]:
                    results = [self.predictor.predict_single_case_streaming(
                        lists[0], None, None if truncs is None else truncs[0], progress_callback=report,
                        save_probabilities=save_probabilities, preprocessed=prefetched[1])]
                else:
                    results = self.predictor.predict_cases_streaming(lists, None, truncs, progress_callback=report,
                                                                     save_probabilities=save_probabilities)
            return list(outputs) if outputs is not None else results
        if truncs is None:
            results = []
            for i, case in enumerate(lists):
                results.append(self.predict(case))
                if report:
                    report('exported', i, len(lists))
            return results
        # predict_from_files overlaps the stages too, but writes dataset.json, plans.json and its arguments next to
        # its outputs: let it write into a temporary folder and move the results
        tmp = tempfile.mkdtemp(prefix='.nnunet_hub_', dir=os.path.dirname(os.path.abspath(truncs[0])))
        tmp_truncs = [os.path.join(tmp, f'case_{i:05d}') for i in range(len(lists))]
        stop = threading.Event()
        watcher = threading.Thread(target=_report_when_written, daemon=True,
                                   args=([t + self.file_ending for t in tmp_truncs], report, stop)) if report else None
        try:
            if watcher:
                watcher.start()
            with self._predictor_output():
                self.predictor.predict_from_files(lists, tmp_truncs, save_probabilities=save_probabilities,
                                                  num_processes_preprocessing=self.num_processes_preprocessing,
                                                  num_processes_segmentation_export=self.num_processes_export)
            stop.set()
            if watcher:
                watcher.join()
            from nnunetv2.utilities.serialization import PROPERTIES_SUFFIX
            for t, final in zip(tmp_truncs, truncs):
                # with save_probabilities, ensemble_folders needs the properties next to the .npz
                for ext in (self.file_ending, '.npz', PROPERTIES_SUFFIX):
                    if os.path.isfile(t + ext):
                        shutil.move(t + ext, final + ext)
        finally:
            stop.set()
            shutil.rmtree(tmp, ignore_errors=True)
        return list(outputs)


def _progress_table(names: Sequence[str]):
    """
    Prints the column header of a batch's progress to stderr and returns report(event, index, total), which adds a
    line for each case that was written ('exported') or failed: case number, seconds since the start, file name.
    """
    start, n = time.time(), len(names)
    width = max(4, 2 * len(str(n)) + 1)
    print(f'  {"case":>{width}}  {"elapsed":>8}  output', file=sys.stderr)

    def report(event, i, total):
        if event in ('exported', 'failed'):
            print(f'  {f"{i + 1}/{n}":>{width}}  {time.time() - start:6.1f} s  {names[i]}'
                  f'{"  FAILED" if event == "failed" else ""}', file=sys.stderr)
    return report


def _report_when_written(files: Sequence[str], report, stop) -> None:
    """
    Progress of a classic batch (predict_from_files reports nothing): report('exported', i, n) as each output file
    appears, until all are there or `stop` is set (a final look then catches the last ones).
    """
    pending = list(range(len(files)))
    while pending:
        last_look = stop.is_set()
        for i in [i for i in pending if os.path.isfile(files[i])]:
            report('exported', i, len(files))
            pending.remove(i)
        if last_look:
            break
        stop.wait(0.2)


def default_device():
    """A CUDA GPU if there is one, else Apple's MPS, else the CPU (with a note, as that is much slower)."""
    import torch
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        print('No CUDA GPU found, running on Apple MPS.', file=sys.stderr)
        return torch.device('mps')
    print('No GPU found, running on the CPU (much slower).', file=sys.stderr)
    return torch.device('cpu')


def load(name: str, **kwargs) -> HubModel:
    """A hub model ready to predict, kept in memory until close(). See HubModel."""
    return HubModel(name, **kwargs)


def predict(name: str, inputs: Union[str, Sequence[str]], output: str, variant: Optional[str] = None,
            folds: Optional[Sequence[Union[int, str]]] = None, tta: bool = False, step_size: float = 0.5,
            revision: Optional[str] = None, device: Optional[str] = None, save_probabilities: bool = False,
            classic: bool = False, num_processes_preprocessing: int = 3, num_processes_segmentation_export: int = 3,
            registry: str = DEFAULT_REGISTRY) -> dict:
    """`nnUNetv2_hub predict`: inputs is a folder or files (see plan_cases), output a file name or a folder."""
    # check the inputs before anything is downloaded
    index = load_index(registry)
    dataset = index['datasets'][resolve(index, name, variant)[0]['dataset']]
    cases, truncs, single_output = plan_cases([inputs] if isinstance(inputs, str) else inputs, output,
                                              len(dataset['channel_names']), dataset['file_ending'])
    with HubModel(name, variant=variant, folds=folds, device=device, tta=tta, step_size=step_size,
                  revision=revision, classic=classic, num_processes_preprocessing=num_processes_preprocessing,
                  num_processes_export=num_processes_segmentation_export, registry=registry,
                  prefetch=cases[0] if len(cases) == 1 else None) as model:
        bold, width = terminal_style(sys.stderr)
        print(model.describe(bold, width, cite=False), file=sys.stderr)
        folder = (os.path.dirname(single_output) or '.') if single_output else output
        print('\n' + Layout(width, bold).heading(f'Predicting {len(cases)} case{"s" * (len(cases) != 1)}',
                                                  f'into {folder}'), file=sys.stderr)
        start = time.time()
        model.predict_batch(cases, [t + model.file_ending for t in truncs], save_probabilities=save_probabilities,
                            progress=True)
        provenance = model.provenance()
        cite = model.citation_text(bold, width)
    record = provenance_file(output, folder=single_output is None)
    with open(record, 'w', encoding='utf-8') as f:
        json.dump(provenance, f, indent=1)
    print('\n' + cite, file=sys.stderr)
    print(f'\nDone in {time.time() - start:.1f} s. What was run (model, settings, labels): {record}', file=sys.stderr)
    return provenance
