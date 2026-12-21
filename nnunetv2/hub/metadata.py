"""
The two hand-filled files of a hub model, and the generated model card.

dataset.yaml - facts about the training data. Written once per dataset; every model trained on the dataset shares it.
    Required: description, source (name, url), license, data_changes ('none' must be said explicitly), a readable
    name for every label. Optional: release, license_per_source, obligations, acknowledgement, citation.
    Non-public data (`private_data: true`, packaged with --private-data): source.url is optional, data_permission (who
    allowed publishing models trained on the data) is required, and share_predictions says whether the cross-validation
    predictions (with case identifiers, per-case results, splits and fingerprint) are published or only the results
    averaged over the cases. A preview image needs share_predictions and an explicit preview: allowed.
hub.yaml - facts about the model. Required: weights_license. Optional: recommended_variant, inference_trainer,
    external_trainer, citation.

`nnUNetv2_hub package` writes both as templates, pre-filled from dataset.json, with TODO where a person has to
answer. Packaging only succeeds once no TODO is left. Everything else (results, folds, patch size, ...) is derived
from nnU-Net's own files and written to the generated model_info.json and README.md.
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from nnunetv2.hub.results import CV_DICE_DEFINITION, cv_dice_text

NNUNET_CITATION = ('Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a '
                   'self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, '
                   '18(2), 203-211.')

# The dataset.json keys nnU-Net reads during planning, training or inference. Only these are taken from the training
# copy of dataset.json into what is published; everything else in it (conversion notes, who converted or checked the
# data, legacy keys) stays out.
DATASET_JSON_FUNCTIONAL_KEYS = ('channel_names', 'labels', 'numTraining', 'file_ending', 'regions_class_order',
                                'overwrite_image_reader_writer')
# what the published dataset.json may hold besides those: facts copied from the reviewed dataset.yaml
DATASET_JSON_PUBLIC_KEYS = ('name', 'description', 'license', 'license_per_source', 'reference', 'citation')

SCHEMA_VERSION = 1
TODO = 'TODO'
# the data license entry of datasets that are not public (private_data: true)
NON_PUBLIC_LICENSE = 'non-public'
# nnU-Net's plans presets and what the model card calls their network. Any other plans are custom plans, which
# hub.yaml must explain (variant_notes).
STANDARD_PLANS = {'nnUNetPlans': 'U-Net (nnU-Net default)', 'nnUNetResEncUNetMPlans': 'ResEnc M',
                  'nnUNetResEncUNetLPlans': 'ResEnc L', 'nnUNetResEncUNetXLPlans': 'ResEnc XL'}
NETWORK_NAMES = {'ResidualEncoderUNet': 'ResEnc', 'PlainConvUNet': 'U-Net'}


def custom_plans_variants(variants: Sequence[str]) -> List[str]:
    """The variants (trainer__plans__configuration) whose plans are not one of nnU-Net's presets."""
    return [v for v in variants if v.split('__')[1] not in STANDARD_PLANS]
# a dataset's identity on the hub and what users type (`nnUNetv2_hub predict kits2019 ...`): lowercase words of
# letters and digits joined by single hyphens, at most 40 characters. Checked by package and by register
SHORT_NAME_RE = re.compile(r'(?=.{1,40}$)[a-z0-9]+(-[a-z0-9]+)*')
# What an input channel actually is (dataset.json imaging_modality). channel_names only declares how nnU-Net normalizes
# a channel (CT, nonCT, noNorm, zscore, ...), which is not always the modality.
IMAGING_MODALITIES = ('CT', 'MRI', 'PET', 'SPECT', 'US', 'X-ray', 'micro-CT', 'light microscopy', 'EM', 'photo',
                      'derived', 'unknown')


def imaging_modality_problems(value, channel_keys: Sequence[str]) -> List[str]:
    """What is wrong with an imaging_modality entry: one value of IMAGING_MODALITIES (or a list of them, when the
    modality varies per case) for every channel key, and nothing else."""
    if not isinstance(value, dict):
        return ['imaging_modality must map every channel (as in channel_names) to its modality']
    problems = []
    keys = [str(k) for k in channel_keys]
    if sorted(map(str, value)) != sorted(keys):
        problems.append(f'imaging_modality needs exactly the channels {keys}, has {sorted(map(str, value))}')
    for k, v in value.items():
        vals = v if isinstance(v, list) else [v]
        if not vals or any(x not in IMAGING_MODALITIES for x in vals):
            problems.append(f'imaging_modality of channel {k} is {v!r}; use one of {", ".join(IMAGING_MODALITIES)} '
                            f'(or a list of them if it varies per case)')
    return problems

# HF accepts these license ids in a model card; anything else is shown as license: other + license_name
HF_LICENSES = ('cc0-1.0', 'cc-by-2.0', 'cc-by-2.5', 'cc-by-3.0', 'cc-by-4.0', 'cc-by-sa-3.0', 'cc-by-sa-4.0',
               'cc-by-nc-2.0', 'cc-by-nc-3.0', 'cc-by-nc-4.0', 'cc-by-nd-4.0', 'cc-by-nc-nd-3.0', 'cc-by-nc-nd-4.0',
               'cc-by-nc-sa-2.0', 'cc-by-nc-sa-3.0', 'cc-by-nc-sa-4.0', 'mit', 'apache-2.0')


class MetadataError(ValueError):
    pass


def _q(s) -> str:
    """A YAML scalar for the templates (yaml.safe_dump of a single value, without the document end marker)."""
    return yaml.safe_dump(s, default_flow_style=True, allow_unicode=True, width=10 ** 6).strip().removesuffix(
        '\n...').strip()


def _looks_cryptic(name: str) -> bool:
    # abbreviations such as PZ, LVC, gtv. Vertebrae (C1, T12, L5) are standard names and stay
    if re.fullmatch(r'[CTLS]\d{1,2}', name):
        return False
    return (len(name) <= 4 and name.isupper()) or (len(name) <= 3 and name.islower())


def weights_license_default(data_license: Optional[str], per_source: bool) -> Optional[str]:
    """
    The weights inherit the data license's NC and SA terms; ND restricts derivatives of the data, not models. Only
    Creative Commons ids are mapped; anything else (data use agreements, mixed sources) has to be decided by hand.
    """
    if not data_license or per_source:
        return None
    m = re.fullmatch(r'(?i)cc-by((?:-nc)?)((?:-nd)?)((?:-sa)?)-(\d\.\d)', data_license.strip())
    if m is None:
        return 'CC0-1.0' if data_license.strip().upper() == 'CC0-1.0' else None
    nc, _nd, sa, version = m.groups()
    return f'CC-BY{nc.upper()}{sa.upper()}-{version}'


def default_short_name(dataset_name: str) -> str:
    """Dataset004_Hippocampus -> hippocampus, Dataset089_BraTS2024_Task06 -> brats2024-task06."""
    name = re.sub(r'^Dataset\d+_', '', dataset_name).lower()
    name = re.sub(r'[^a-z0-9]+', '-', name).strip('-')
    return name[:40].rstrip('-') or 'dataset'


def label_entries(dataset_json: dict) -> List[Tuple[str, object]]:
    """(name, value) of every label or region a model predicts: background and the ignore label are left out."""
    return [(k, v) for k, v in dataset_json['labels'].items() if k not in ('background', 'ignore')]


def dataset_template(dataset_name: str, training_dataset_json: dict, raw_dataset_json: Optional[dict],
                     private_data: bool = False) -> str:
    """private_data: the template for non-public data (see the module docstring)."""
    raw = raw_dataset_json if raw_dataset_json is not None else training_dataset_json
    raw_names_by_value = {str(v): k for k, v in raw.get('labels', {}).items()}

    def field(key, fallback=TODO):
        v = raw.get(key)
        return v if v not in (None, '', []) else fallback

    lic = field('license', field('licence'))
    per_source = raw.get('license_per_data_source')
    reference = raw.get('reference')
    url = reference[0] if isinstance(reference, list) and reference else (reference or (None if private_data else TODO))
    if private_data:
        lic, per_source = NON_PUBLIC_LICENSE, None
    citation = raw.get('citation') or []
    if isinstance(citation, str):
        citation = [citation]

    lines = [
        f'# Facts about the training data of {dataset_name}. Shared by every model trained on this dataset.',
        '# Replace every TODO, then run nnUNetv2_hub package again.',
        f'schema_version: {SCHEMA_VERSION}',
        f'dataset: {_q(dataset_name)}',
        "# The dataset's name on the hub, and what users type: the name people know, in lowercase letters, digits",
        '# and hyphens (btcv, acdc). Spell out the year of datasets with several yearly editions (kits2019, atm2022)',
        '# and add the task for challenges with several (brats2024-goat). Models trained on exactly the same cases',
        '# and splits share a short_name; different data (other cases, changed labels) needs its own.',
        f'short_name: {_q(default_short_name(dataset_name))}',
        f'description: {_q(field("description"))}',
    ]
    if private_data:
        lines += [
            '# The data is not public.',
            'private_data: true',
            '# Who allowed publishing models trained on this data (and what share_predictions and preview publish),',
            "# e.g. the data protection office or ethics board of your institution, with a reference.",
            f'data_permission: {TODO}',
            '# true: publish the cross-validation predictions (segmentations of the training cases, named by case',
            '# identifier), the per-case results, the splits and the dataset fingerprint (size and spacing of every',
            '# case), as for public data. false: only the cross-validation results averaged over the cases.',
            f'share_predictions: {TODO}',
        ]
    lines += [
        'source:',
        f'  name: {_q(field("name", dataset_name))}',
        f'  release: {_q(field("release", None))}',
    ]
    if private_data:
        lines.append('  # optional for non-public data: a paper or page that describes the data, or null')
    lines += [
        f'  url: {_q(url)}',
        '# SPDX id (CC-BY-SA-4.0) or the name of the terms. For data from several sources with different licenses,',
        '# also fill license_per_source.' + (f' For non-public data: {NON_PUBLIC_LICENSE}, or the name of the terms '
                                            f'it is under.' if private_data else ''),
        f'license: {_q(lic)}',
    ]
    if per_source:
        lines.append('license_per_source:')
        for src, entry in per_source.items():
            src_license = entry.get('license') if isinstance(entry, dict) else entry
            lines.append(f'  {_q(src)}: {_q(src_license)}')
    else:
        lines.append('license_per_source: {}')
    lines += [
        '# What the license asks for beyond citing, e.g. "inform the data provider of published results".',
        'obligations: []',
        '# A sentence the data provider requires in publications, verbatim. null if there is none.',
        'acknowledgement: null',
    ]
    if private_data:
        lines += [
            '# Show one slice of a validation case (image, reference and prediction) on the model card? This publishes',
            '# an image of the data. allowed (say why in preview_note; needs share_predictions: true) or not allowed.',
            f'preview: {TODO}',
        ]
    else:
        lines += [
            '# The model card shows one slice of a validation case if the license allows sharing adapted material (CC0,',
            '# CC BY without ND). To decide otherwise: preview: allowed (and say why in preview_note) or not allowed.',
            'preview: null',
        ]
    lines += [
        '# Optional: preview_case (the case to show) and preview_flip (vertical or horizontal, for wrong headers).',
        'preview_note: null',
        'citation:' if citation else 'citation: []',
    ]
    lines += [f'  - {_q(c)}' for c in citation]
    lines += [
        '# Every change made to the data compared to the source: labels merged, removed or redrawn, cases left out,',
        '# images converted or cropped, grouped splits. Write none if nothing was changed.',
        f'data_changes: {TODO}',
        '# Optional: a note shown next to the cross-validation results, e.g. how they compare with the numbers of a',
        '# challenge or paper that uses another metric. null if not needed.',
        'results_note: null',
        '# What each input channel actually is: ' + ', '.join(IMAGING_MODALITIES) + '; a list if it varies per',
        '# case ([CT, MRI]). channel_names in dataset.json only declares the normalization (nonCT, noNorm, ...).',
        'imaging_modality:',
    ]
    channels = training_dataset_json.get('channel_names') or {}
    raw_im = raw.get('imaging_modality')
    raw_im = raw_im if isinstance(raw_im, dict) and not imaging_modality_problems(raw_im, list(channels)) else {}
    for k, name in channels.items():
        v = raw_im.get(str(k), raw_im.get(k))
        if v is None:
            lines.append(f'  {_q(str(k))}: {TODO}  # channel name: {name}')
        else:
            lines.append(f'  {_q(str(k))}: {_q(v) if not isinstance(v, list) else "[" + ", ".join(_q(x) for x in v) + "]"}'
                         f'  # channel name: {name}')
    lines += [
        '# A readable name for every label, keyed by its name in dataset.json. Spell out abbreviations.',
        'labels:',
    ]
    for name, value in label_entries(training_dataset_json):
        display = raw_names_by_value.get(str(value), name).replace('_', ' ')
        if _looks_cryptic(display):
            lines.append(f'  {_q(name)}: {TODO}  # what is "{display}"?')
        else:
            lines.append(f'  {_q(name)}: {_q(display)}')
    return '\n'.join(lines) + '\n'


def hub_template(dataset_name: str, data_license: Optional[str], per_source: bool, variants: List[str]) -> str:
    default = weights_license_default(data_license, per_source) or TODO
    lines = [
        f'# Facts about this model of {dataset_name}. Replace every TODO, then run nnUNetv2_hub package again.',
        f'schema_version: {SCHEMA_VERSION}',
        f'dataset: {_q(dataset_name)}',
        '# Weights inherit the NC and SA terms of the data license; ND restricts the data, not models.' if
        data_license != NON_PUBLIC_LICENSE else
        '# The data is not public: you (and your institution) choose the license of the weights, e.g. CC-BY-4.0.',
        f'weights_license: {_q(default)}',
        '# The variant nnUNetv2_hub predict runs by default. null = the one with the best cross-validation Dice.',
        '# Available: ' + ', '.join(variants),
        'recommended_variant: null',
        '# Only for trainers that are not part of nnU-Net: the nnU-Net trainer that builds the same network,',
        '# e.g. {MyTrainer: nnUNetTrainer}.',
        'inference_trainer: {}',
        '# Only if no nnU-Net trainer can build the network: where the trainer lives and how to set it up.',
        '# {url: ..., commit: ..., instructions: ...}',
        'external_trainer: null',
        '# Variants with custom plans (not nnUNetPlans or nnUNetResEncUNet{M,L,XL}Plans) need a note for the model card:',
        '# which network preset they build on and what is custom (patch size, spacing, resampling, ...).',
        'variant_notes: ' + ('{}' if not custom_plans_variants(variants) else
                             '\n' + '\n'.join(f'  {v}: {TODO}' for v in custom_plans_variants(variants))),
        'citation: []',
    ]
    return '\n'.join(lines) + '\n'


def todos(obj, path='') -> List[str]:
    """Where (dotted paths) a loaded dataset.yaml / hub.yaml still holds TODO."""
    if isinstance(obj, str):
        return [path] if TODO in obj else []
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in todos(v, f'{path}.{k}' if path else str(k))]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in todos(v, f'{path}[{i}]')]
    return []


def load_yaml(filename: str) -> dict:
    with open(filename, encoding='utf-8') as f:
        content = yaml.safe_load(f)
    if not isinstance(content, dict):
        raise MetadataError(f'{filename} does not hold a YAML mapping')
    return content


def validate_dataset_meta(meta: dict, dataset_name: str, training_dataset_json: dict) -> List[str]:
    problems = [f'dataset.yaml: {p} is still TODO' for p in todos(meta)]
    if meta.get('schema_version') != SCHEMA_VERSION:
        problems.append(f'dataset.yaml: schema_version must be {SCHEMA_VERSION}')
    if meta.get('dataset') != dataset_name:
        problems.append(f'dataset.yaml: dataset is {meta.get("dataset")!r}, expected {dataset_name!r}')
    for key in ('description', 'license', 'data_changes'):
        if not meta.get(key):
            problems.append(f'dataset.yaml: {key} is required')
    short = meta.get('short_name')
    if not isinstance(short, str) or not SHORT_NAME_RE.fullmatch(short):
        problems.append('dataset.yaml: short_name must be lowercase letters and digits, words joined by single '
                        'hyphens, at most 40 characters')
    private = meta.get('private_data')
    if private not in (None, True, False):
        problems.append('dataset.yaml: private_data must be true, false or null')
    source = meta.get('source') or {}
    for key in ('name',) if private else ('name', 'url'):
        if not source.get(key):
            problems.append(f'dataset.yaml: source.{key} is required')
    if private:
        if not isinstance(meta.get('data_permission'), str) or not meta['data_permission'].strip():
            problems.append('dataset.yaml: data_permission is required for non-public data (who allowed publishing '
                            'models trained on it)')
        if meta.get('share_predictions') not in (True, False, TODO):
            problems.append('dataset.yaml: share_predictions must be true or false')
        if meta.get('preview') == 'allowed' and meta.get('share_predictions') is not True:
            problems.append('dataset.yaml: preview: allowed needs share_predictions: true (the preview shows a '
                            'cross-validation prediction)')
    labels = meta.get('labels') or {}
    expected = [name for name, _ in label_entries(training_dataset_json)]
    missing = [n for n in expected if not labels.get(n)]
    extra = [n for n in labels if n not in expected]
    if missing:
        problems.append(f'dataset.yaml: labels needs a readable name for {missing}')
    if extra:
        problems.append(f'dataset.yaml: labels lists {extra}, which are not labels of this dataset')
    if meta.get('preview') not in (None, 'allowed', 'not allowed', TODO):
        problems.append("dataset.yaml: preview must be null, 'allowed' or 'not allowed'")
    if meta.get('preview') == 'allowed' and not meta.get('preview_note'):
        problems.append('dataset.yaml: preview: allowed needs a preview_note saying why')
    if meta.get('preview_flip') not in (None, 'vertical', 'horizontal'):
        problems.append("dataset.yaml: preview_flip must be null, 'vertical' or 'horizontal'")
    if meta.get('results_note') is not None and not isinstance(meta['results_note'], str):
        problems.append('dataset.yaml: results_note must be text or null')
    if meta.get('imaging_modality') is None:
        problems.append('dataset.yaml: imaging_modality is required (what each input channel actually is)')
    else:
        problems += [f'dataset.yaml: {p}' for p in
                     imaging_modality_problems(meta['imaging_modality'], list(training_dataset_json.get('channel_names') or {}))]
    return problems


def validate_hub_meta(meta: dict, dataset_name: str, variants: List[str]) -> List[str]:
    problems = [f'hub.yaml: {p} is still TODO' for p in todos(meta)]
    if meta.get('schema_version') != SCHEMA_VERSION:
        problems.append(f'hub.yaml: schema_version must be {SCHEMA_VERSION}')
    if meta.get('dataset') != dataset_name:
        problems.append(f'hub.yaml: dataset is {meta.get("dataset")!r}, expected {dataset_name!r}')
    if not meta.get('weights_license'):
        problems.append('hub.yaml: weights_license is required')
    rec = meta.get('recommended_variant')
    if rec is not None and rec not in variants:
        problems.append(f'hub.yaml: recommended_variant {rec!r} is not one of {variants}')
    if meta.get('external_trainer'):
        ext = meta['external_trainer']
        if not isinstance(ext, dict) or not all(ext.get(k) for k in ('url', 'commit', 'instructions')):
            problems.append('hub.yaml: external_trainer needs url, commit and instructions')
    inference = meta.get('inference_trainer') or {}
    if not isinstance(inference, dict) or not all(isinstance(k, str) and isinstance(t, str)
                                                  for k, t in inference.items()):
        problems.append('hub.yaml: inference_trainer maps trainer names to nnU-Net trainers, e.g. '
                        '{MyTrainer: nnUNetTrainer}')
    else:
        unknown = sorted(set(inference) - {v.split('__')[0] for v in variants})
        if unknown:
            problems.append(f'hub.yaml: inference_trainer names trainers no packaged variant was trained with: '
                            f'{unknown}')
    notes = meta.get('variant_notes') or {}
    if not isinstance(notes, dict) or not all(isinstance(k, str) and isinstance(t, str) for k, t in notes.items()):
        problems.append('hub.yaml: variant_notes maps variant names to a note, e.g. {MyTrainer__myPlans__3d_fullres: '
                        '"ResEnc L network with a 192x192x192 patch at 1.5 mm"}')
    else:
        unknown = sorted(set(notes) - set(variants))
        if unknown:
            problems.append(f'hub.yaml: variant_notes names variants that are not packaged: {unknown}')
        for v in custom_plans_variants(variants):
            if not (notes.get(v) or '').strip():
                problems.append(f'hub.yaml: variant_notes needs a note for {v}: its plans ({v.split("__")[1]}) are '
                                f'not one of nnU-Net\'s presets, so say which network preset they build on and what '
                                f'is custom')
    return problems


def hf_license(license_id: str) -> Tuple[str, Optional[str]]:
    """(license, license_name) for the model card front matter."""
    lid = license_id.strip().lower()
    if lid in HF_LICENSES:
        return lid, None
    return 'other', re.sub(r'[^a-z0-9.-]+', '-', lid).strip('-')


def label_values(labels: dict, regions_class_order: Optional[Sequence[int]] = None) -> Dict[str, int]:
    """
    The value every label has in the predicted segmentation files, keyed by its name in dataset.json (background
    and the ignore label left out). A region-based model writes regions_class_order[i] where its i-th region is.
    """
    names = [k for k, _ in label_entries({'labels': labels})]
    if regions_class_order:
        return {k: int(v) for k, v in zip(names, regions_class_order)}
    return {k: int(labels[k]) for k in names}


def label_table(readable: dict, values: Dict[str, int], region_based: bool = False) -> List[str]:
    """Markdown table: value in the output file, readable name, name in dataset.json."""
    rows = ['| Value | Label | Name in dataset.json |', '| --- | --- | --- |', '| 0 | background | background |']
    order = list(values) if region_based else sorted(values, key=lambda k: values[k])
    rows += [f'| {values[k]} | {readable.get(k, k)} | {k} |' for k in order]
    if region_based:
        rows += ['', 'Region-based model: the regions overlap (dataset.json lists the labels each region covers). '
                     'Each voxel gets the value of the last region in this table that contains it.']
    return rows


def example_inputs(channel_names: dict, file_ending: str) -> List[str]:
    """Input file names for usage examples: image.nii.gz, or one name per channel (flair.nii.gz t1w.nii.gz ...)."""
    if len(channel_names) == 1:
        return ['image' + file_ending]
    names = []
    for i, c in enumerate(channel_names.values()):
        n = re.sub(r'[^a-z0-9]+', '_', str(c).lower()).strip('_') or f'channel{i}'
        names.append(n if n not in names else f'{n}_{i}')
    return [n + file_ending for n in names]


def usage_lines(short_name: str, channel_names: dict, file_ending: str) -> List[str]:
    files = example_inputs(channel_names, file_ending)
    arg = repr(files[0]) if len(files) == 1 else repr(files)
    out = ['```bash', f'nnUNetv2_hub predict {short_name} -i {" ".join(files)} -o seg{file_ending}', '```', '',
           '```python', 'from nnunetv2.hub import load', '', f'model = load({short_name!r})',
           f'seg = model.predict({arg})  # numpy array with the label values below', '```', '']
    if len(files) > 1:
        out += [f'One file per channel, in this order: {", ".join(map(str, channel_names.values()))}.', '']
    return out


def model_citations(info: dict) -> List[str]:
    """Papers a model needs cited because of how it was trained (ResEnc plans)."""
    if any('ResEnc' in d['plans'] for d in info['variants'].values()):
        return ['Isensee, F., Wald, T., Ulrich, C., Baumgartner, M., Roy, S., Maier-Hein, K., & Jaeger, P. F. (2024). '
                'nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation. MICCAI 2024.']
    return []


def public_dataset_json(training_dataset_json: dict, dataset_meta: dict) -> dict:
    """
    The dataset.json that is published, in the model folders and in every checkpoint's init_args: the keys nnU-Net
    reads from the training copy (DATASET_JSON_FUNCTIONAL_KEYS), plus name, description, license and citations from
    the reviewed dataset.yaml.
    """
    out = {k: training_dataset_json[k] for k in DATASET_JSON_FUNCTIONAL_KEYS if k in training_dataset_json}
    out['name'] = dataset_meta['dataset']
    out['description'] = dataset_meta['description']
    out['license'] = dataset_meta['license']
    if dataset_meta.get('license_per_source'):
        out['license_per_source'] = dict(dataset_meta['license_per_source'])
    url = (dataset_meta.get('source') or {}).get('url')
    out['reference'] = [url] if url else []
    out['citation'] = list(dataset_meta.get('citation') or [])
    return out


def public_dataset_json_problems(dataset_json: dict) -> List[str]:
    """Keys of a published dataset.json that are not allowed (anything not in the two key lists)."""
    allowed = set(DATASET_JSON_FUNCTIONAL_KEYS) | set(DATASET_JSON_PUBLIC_KEYS)
    return sorted(set(dataset_json) - allowed)


def preview_allowed(dataset_meta: dict) -> Tuple[bool, str]:
    """
    Whether the model card may show a slice of a training case: only if every source license allows sharing adapted
    material (CC0 or a CC BY license without ND). Unknown licenses, data use agreements and ND do not. dataset.yaml
    can override this with `preview: allowed` (with a `preview_note` saying why) or `preview: not allowed`. Non-public
    data only with an explicit `preview: allowed` and share_predictions: true.
    """
    if dataset_meta.get('private_data'):
        if dataset_meta.get('preview') == 'allowed' and dataset_meta.get('share_predictions') is True:
            return True, f'allowed in dataset.yaml: {dataset_meta.get("preview_note")}'
        return False, 'the data is not public'
    if dataset_meta.get('preview') == 'allowed':
        return True, f'allowed in dataset.yaml: {dataset_meta.get("preview_note")}'
    if dataset_meta.get('preview') == 'not allowed':
        return False, 'not allowed in dataset.yaml'
    per_source = dataset_meta.get('license_per_source') or {}
    for lic in (per_source.values() if per_source else [dataset_meta['license']]):
        s = re.sub(r'[\s_]+', '-', str(lic).strip().lower())
        if not (s.startswith('cc0') or s.startswith('cc-by')) or '-nd' in s:
            return False, f'the data license ({lic}) does not allow sharing adapted material'
    return True, 'the data license allows sharing adapted material with attribution'


def source_lines(dataset_meta: dict) -> List[str]:
    """
    The first lines of the training data section of model and dataset cards: the source (a link if it has a URL),
    the data license (per source if there are several) and, for non-public data, who allowed publishing models
    trained on it.
    """
    src = dataset_meta['source']
    name = src['name'] + (f', {src["release"]}' if src.get('release') else '')
    out = [f'- Source: [{name}]({src["url"]})' if src.get('url') else f'- Source: {name}',
           f'- Data license: {dataset_meta["license"]}']
    out += [f'  - {s}: {sl}' for s, sl in (dataset_meta.get('license_per_source') or {}).items()]
    if dataset_meta.get('private_data'):
        out.append(f'- Permission to publish models trained on this data: {dataset_meta.get("data_permission")}')
    return out


def _dims(values, digits: int = 4) -> str:
    """'a x b x c': integers (patch sizes) as they are, floats (spacings) with `digits` significant digits."""
    return ' x '.join(str(v) if isinstance(v, int) else f'{float(v):.{digits}g}' for v in values) if values else '?'


def network_label(variant_info: dict) -> str:
    """What the model card calls the network of a variant: the preset of standard plans, else the network class."""
    plans = variant_info.get('plans')
    if plans in STANDARD_PLANS:
        return STANDARD_PLANS[plans]
    net = variant_info.get('network')
    return f'{NETWORK_NAMES.get(net, net) if net else "network"}, custom plans `{plans}`'


def variants_section(info: dict, hub_meta: dict) -> List[str]:
    """Model card section: network, patch size and spacing of every variant, and the notes on custom plans."""
    out = ['## Variants', '', 'The network sees the image resampled to the spacing below, in patches of the patch size; '
           'the segmentation is written in the geometry of the input.', '',
           '| Variant | Network | Patch size (voxels) | Spacing (mm) | Parameters | Test-time mirroring |',
           '| --- | --- | --- | --- | --- | --- |']
    for v, d in sorted(info['variants'].items()):
        mirror = d.get('mirroring_axes')
        params = f'{d["num_parameters"] / 1e6:.0f} M' if d.get('num_parameters') else '?'
        out.append(f'| `{v}` | {network_label(d)} | {_dims(d.get("patch_size"))} | {_dims(d.get("spacing"))} | '
                   f'{params} | {"axes " + ", ".join(map(str, mirror)) if mirror else "no"} |')
    notes = hub_meta.get('variant_notes') or {}
    custom = custom_plans_variants(sorted(info['variants']))
    if custom:
        out.append('')
        for v in custom:
            d = info['variants'][v]
            extra = f', batch size {d["batch_size"]}' if d.get('batch_size') else ''
            planner = f', planner `{d["planner"]}`' if d.get('planner') else ''
            out.append(f'- `{v}` uses custom plans (`{d["plans"]}`{planner}{extra}): {notes.get(v, "").strip()}')
    return out + ['']


def render_readme(dataset_meta: dict, hub_meta: dict, info: dict, repo_id: Optional[str] = None) -> str:
    """The model card. repo_id (known when uploading) adds how to run exactly this repo."""
    lic, lic_name = hf_license(hub_meta['weights_license'])
    front = {'library_name': 'nnunet', 'license': lic, 'tags': ['nnU-Net', 'medical-imaging', 'segmentation']}
    if lic_name:
        front['license_name'] = lic_name
    out = ['---', yaml.safe_dump(front, sort_keys=False).strip(), '---', '']
    name = info['dataset']
    short = dataset_meta['short_name']
    out += [f'# nnU-Net: {name}', '', dataset_meta['description'], '']
    preview = info.get('preview')
    if preview:
        src = dataset_meta['source']
        out += [f'![{preview["case"]}]({preview["file"]})', '',
                f'*Validation case `{preview["case"]}` (fold {preview["fold"]}): image, reference segmentation and the '
                f'cross-validation prediction of `{preview["variant"]}`, which did not see this case in training. '
                f'Image and reference: {src["name"]}, {dataset_meta["license"]}; one slice, intensities windowed, '
                f'labels overlaid.*', '']
    default = info['default_variant']
    out += ['## Use it', ''] + usage_lines(short, info['channel_names'], info['file_ending'])
    which = f'`{short}` runs the best model of this dataset on the hub'
    which += f'; `{repo_id}` in its place runs this repo.' if repo_id else '.'
    tta = ', without test-time mirroring; `--tta` adds it (slightly better results, up to 8x slower)'
    out += [which + f' This repo runs `{default}` with '
            f'{"fold_all" if info["variants"][default]["has_fold_all"] else "the ensemble of folds 0-4"}'
            f'{tta if info["variants"][default]["mirroring_axes"] else ""}.', '']
    ext = hub_meta.get('external_trainer')
    if ext:
        out += ['## Trainer', '', 'This model needs a trainer that is not part of nnU-Net. Set it up yourself and '
                'point `nnUNet_extTrainer` to the folder that holds it; running non-official code is at your own '
                'risk.', '', f'- Code: {ext["url"]} at commit `{ext["commit"]}`', f'- Setup: {ext["instructions"]}',
                '']
    built_by = {v: d['inference_trainer'] for v, d in info['variants'].items() if d.get('inference_trainer')}
    if built_by:
        out += [] if ext else ['## Trainer', '']
        out += [f'- `{v}` was trained with `{v.split("__")[0]}`; its network is built by `{t}`, which is part of '
                f'nnU-Net.' for v, t in sorted(built_by.items())] + ['']

    out += variants_section(info, hub_meta)

    out += ['## Input', '', '| Channel | Name |', '| --- | --- |']
    out += [f'| {k} | {v} |' for k, v in info['channel_names'].items()]
    out += ['', f'File ending `{info["file_ending"]}`.', '']

    rco = info.get('regions_class_order')
    out += ['## Labels', ''] + label_table(dataset_meta['labels'], label_values(info['labels'], rco), bool(rco)) + ['']

    if not info.get('cross_validation', True):
        n = info.get('num_training_cases')
        out += ['## Results', '', f'This model was not cross-validated: each variant is one network trained on all '
                f'{str(n) + " " if n else ""}training cases (`fold_all`), so there is no CV Dice and it is not ranked '
                f'against other models.', '']
        if dataset_meta.get('results_note'):
            out += [f'**Note:** {dataset_meta["results_note"]}', '']
        out += ['| Variant |', '| --- |'] + [f'| `{v}`{" (default)" if v == default else ""} |'
                                             for v in sorted(info['variants'])] + ['']
    else:
        out += ['## Cross-validation results', '', CV_DICE_DEFINITION, '']
        if dataset_meta.get('results_note'):
            out += [f'**Note:** {dataset_meta["results_note"]}', '']
        out += ['| Variant | CV Dice | fold_all |', '| --- | --- | --- |']
        for v, d in sorted(info['variants'].items(), key=lambda x: -(x[1]['cv_dice'] or 0)):
            mark = ' (default)' if v == default else ''
            out.append(f'| `{v}`{mark} | {cv_dice_text(d["cv_dice"])} | {"yes" if d["has_fold_all"] else "no"} |')
        if dataset_meta.get('private_data') and not info.get('predictions_published', True):
            out += ['', 'The model was trained and cross-validated on non-public data. Published are only the results '
                    'averaged over the cases, per label: pooled in `crossval_results_folds_0_1_2_3_4/summary.json` and '
                    'per fold in `validation/summary.json` of each variant. Predictions, case identifiers and splits '
                    'are not published, so nobody else can check or reproduce these numbers, and no other model is '
                    'ranked against this one.', '']
        elif dataset_meta.get('private_data'):
            out += ['', 'The model was trained and cross-validated on non-public data. Every fold\'s validation '
                    'predictions and summary.json (per-label and per-case values) are in this repo, next to the '
                    'splits, but the images and reference segmentations are not public, so nobody else can check or '
                    'reproduce these numbers.', '']
        else:
            out += ['', 'Every fold\'s validation predictions and summary.json (per-label and per-case values) are in '
                    'this repo, next to the splits.', '']

    out += ['## Training data', '']
    out += source_lines(dataset_meta)
    out.append(f'- Changes made to the data: {dataset_meta["data_changes"]}')
    for o in dataset_meta.get('obligations') or []:
        out.append(f'- Obligation: {o}')
    out += ['']
    if dataset_meta.get('acknowledgement'):
        out += ['## Acknowledgement', '', dataset_meta['acknowledgement'], '']

    data_license = 'is not public' if dataset_meta.get('private_data') else 'has no published license' \
        if dataset_meta['license'].strip().lower() == 'unknown' else f'is licensed under {dataset_meta["license"]}'
    out += ['## License', '', f'The weights are licensed under {hub_meta["weights_license"]}. The data they were '
            f'trained on {data_license}.', '']

    citations = list(dict.fromkeys(list(dataset_meta.get('citation') or []) + list(hub_meta.get('citation') or [])
                                   + model_citations(info)))
    out += ['## Citation', '', 'If you use this model, please cite nnU-Net and the dataset:', '',
            f'- {NNUNET_CITATION}']
    out += [f'- {c}' for c in citations]
    out += ['']
    return '\n'.join(out)
