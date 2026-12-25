"""Entry point `nnUNetv2_hub`."""
import argparse
import os
import sys

from nnunetv2.configuration import _getDefaultValue
from nnunetv2.hub.registry import DEFAULT_REGISTRY
from nnunetv2.hub.results import cv_dice_text


def _package(args):
    import torch
    from nnunetv2.hub.package import package
    device = torch.device(args.device) if args.device else None
    info = package(args.d, args.o, variants=args.variants, keep_fp32=args.keep_fp32, device=device,
                   fold_all_only=args.fold_all_only, private_data=args.private_data)
    if info is None:
        raise SystemExit(1)


def _upload(args):
    from nnunetv2.hub.upload import upload
    upload(args.folder, args.repo_id, public=args.public, commit_message=args.message)
    if args.register:
        from nnunetv2.hub.registry import register
        register(args.repo_id, registry=args.registry)
    if args.collection:
        from nnunetv2.hub.registry import add_to_collection
        add_to_collection(args.repo_id, title=args.collection)


def _register(args):
    from nnunetv2.hub.registry import register
    register(args.repo_id, revision=args.revision, registry=args.registry, create_pr=True if args.pr else None,
             update_dataset=args.update_dataset)


def _build_index(args):
    from nnunetv2.hub.registry import rebuild_index
    rebuild_index(args.registry)


def _print(obj, as_json: bool, text: str):
    import json
    print(json.dumps(obj, indent=1) if as_json else text)


def search_table(rows: list, bold: bool = False) -> str:
    """
    One row per model, as search() ordered them: the name to use in other commands (in bold with bold=True, for
    terminals), inputs, weights license, the rank among the models of its dataset (only if a dataset has several),
    and the labels that matched the query with their own CV Dice (without a match: the first labels).
    """
    if not rows:
        return 'no matching model'

    def labels(r):
        if r['matched_labels']:
            shown = ', '.join(l['label'] + ('' if l['cv_dice'] is None else f' {l["cv_dice"]:.2f}')
                              for l in r['matched_labels'])
            rest = r['num_labels'] - len(r['matched_labels'])
            text = shown + (f' (+{rest} other label{"s" if rest > 1 else ""})' if rest else '')
        else:
            text = ', '.join(r['labels'][:4]) + (f', ... ({r["num_labels"]} labels)' if r['num_labels'] > 4 else '')
        flags = (['community'] if r['tier'] != 'official' else []) + \
            (['needs external trainer'] if r['needs_external_trainer'] else []) + \
            (['non-public data'] if r.get('private_data') else []) + \
            (['no cross-validation'] if r['cv_dice'] is None else [])
        return text + ''.join(f'  [{f}]' for f in flags)

    several = any(r['models_in_dataset'] > 1 for r in rows)
    header = ['name', 'inputs', 'weights license'] + (['rank'] if several else []) + \
        ['labels (CV Dice of the matching ones)' if any(r['matched_labels'] for r in rows) else 'labels']
    table = [header] + [
        [r['short_name'] or r['dataset'] if r['rank_in_dataset'] == 1 else r['model'],
         r['modality'] if r['channels'] == [r['modality']] else f'{r["modality"]} ({", ".join(r["channels"])})',
         r['weights_license']] +
        ([f'{r["rank_in_dataset"]} of {r["models_in_dataset"]}' if r['models_in_dataset'] > 1 else ''] if several
         else []) + [labels(r)] for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(header) - 1)]
    lines = ['  '.join([c.ljust(w) for c, w in zip(row, widths)] + [row[-1]]).rstrip() for row in table]
    if bold:  # the name column of the model rows; padding is computed on the plain text
        lines = [lines[0]] + [f'\033[1m{row[0]}\033[0m{line[len(row[0]):]}' for row, line in zip(table[1:], lines[1:])]
    note = ('CV Dice: per label, from the 5-fold cross-validation on the model\'s own dataset. Compare it only between '
            'models of the same dataset.\nAll labels, inputs and citations: nnUNetv2_hub info NAME')
    return '\n'.join(lines) + '\n\n' + note


def _search(args):
    from nnunetv2.hub.client import load_index, search
    rows = search(load_index(args.registry), text=' '.join(args.text) if args.text else None, label=args.label,
                  channel=args.channel, license=args.license, commercial=args.commercial, modality=args.modality)
    bold = sys.stdout.isatty() and not os.environ.get('NO_COLOR')
    _print([{k: v for k, v in r.items() if k != 'description'} for r in rows], args.json, search_table(rows, bold))


def info_text(record: dict, variant: str, ds: dict, folds: list, cite: list, dice: dict, bold: bool = False,
              width: int = 100) -> str:
    """
    `nnUNetv2_hub info` for people: sections with aligned fields, a label table and one block per variant, wrapped
    to `width` and never inside a word, so URLs stay whole. The layout adds only ASCII. Scripts use --json, which
    carries the same and more.
    """
    from nnunetv2.hub.text import Layout
    t = Layout(width, bold)
    wrap, field, heading = t.wrap, t.field, t.heading

    def shape(x):
        return ' x '.join(str(i) for i in x)

    def items(parts, indent):
        """parts joined by ', ', wrapped between parts; inside a part only if it alone is wider than the line."""
        chunks = [p + (',' if i < len(parts) - 1 else '') for i, p in enumerate(parts)]
        return wrap(' '.join(c.replace(' ', '\x00') if len(c) <= width - indent else c for c in chunks),
                    ' ' * indent).replace('\x00', ' ')

    def dice_cell(value):  # None: no CV Dice for this label; NaN: the label occurs in no reference case
        return '' if value is None else 'n/a' if value != value else f'{value:.2f}'

    source = (ds.get('source') or {}).get('name', '')
    out = [wrap(f'{record["repo_id"]}  @{record["revision"][:8]}  ({record["tier"]})', '', '  ',
                strong=len(record['repo_id'])), '',
           heading('Dataset'),
           field('name', ds['short_name'] + (f'  ({source})' if source else '')),
           field('trained as', record['nnunet_dataset']),
           field('about', ds.get('description'))]
    if ds.get('private_data'):
        out += [field('data', 'not public: nobody else can check or reproduce the CV Dice'),
                field('permission', ds.get('data_permission'))]
    out += ['', heading('Input'),
            field('channels', ', '.join(f'{i}: {c}' for i, c in enumerate(ds['channel_names'].values())) +
                  '  (in this order)'),
            field('file type', ds['file_ending']), '']

    labels = sorted((ds.get('label_values') or {}).items(), key=lambda kv: kv[1])
    out += [heading('Labels', '(value in the output, CV Dice of the selected variant)'), '  value  CV Dice  name']
    out += [wrap((ds.get('labels') or {}).get(k, k), f'  {v:>5}  {dice_cell(dice.get(k)):>7}  ') for k, v in labels]

    out += ['', heading('License'), field('data', ds.get('license')), field('weights', record['weights_license'])]
    out += [field('obligation', o) for o in ds.get('obligations') or []]
    if ds.get('acknowledgement'):
        out.append(field('required', f'acknowledgement: {ds["acknowledgement"]}'))
    if record['needs_external_trainer']:
        ext = record.get('external_trainer') or {}
        out += ['', heading('Needs an external trainer', '(not part of nnU-Net, you set it up yourself)')]
        out += [field('code', ext['url']), field('commit', ext['commit']), field('setup', ext['instructions'])] \
            if ext else [wrap('see the model card', '  ')]

    cross_validated = record.get('cross_validation', True)
    out += ['', heading('Variants', f'(* = runs by default, folds {",".join(folds)})')]
    if folds == ['all']:
        out.append(wrap('fold all: one network trained on all training cases; ' +
                        ('the CV Dice comes from the 5 cross-validation folds' if cross_validated else
                         'this model has no cross-validation and no CV Dice'), '  '))
    name_width = max((len(v) for v in record['variants']), default=0)
    for v, d in sorted(record['variants'].items(), key=lambda x: -(x[1]['cv_dice'] or 0)):
        half = d.get('weights_half_precision')
        details = ([d['network']] if d.get('network') else []) + \
            [f'{d["num_parameters"] / 1e6:.0f} M params', f'patch {shape(d["patch_size"])}',
             f'spacing {" x ".join(f"{float(s):.4g}" for s in d["spacing"])}', f'mirroring {"yes" if d["mirroring_axes"] else "no"}',
             f'fold all {"yes" if d["has_fold_all"] else "no"}'] + \
            ([] if half is None else ['fp16 weights (conv/linear)' if half else 'fp32 weights']) + \
            ([f'network built by {d["inference_trainer"]}'] if d.get('inference_trainer') else [])
        out += [wrap(f'{v.ljust(name_width)}  CV Dice {cv_dice_text(d["cv_dice"])}',
                     f'  {"*" if v == variant else " "} ', '      ', strong=len(v) if v == variant else 0),
                items(details, 6)]

    out += ['', heading('Cite', '(prediction adds the streaming inference paper when it uses that predictor)')]
    out += [wrap(c, '  - ', '    ') for c in cite]
    return '\n'.join(out)


def _info(args):
    from nnunetv2.hub.text import terminal_style
    from nnunetv2.hub.client import citations, default_folds, label_dice, load_index, resolve
    index = load_index(args.registry)
    record, variant = resolve(index, args.name, args.variant)
    ds = index['datasets'][record['dataset']]
    folds = [str(f) for f in default_folds(record, variant)]
    cite = citations(record, ds, streaming=False)
    out = {'model': record, 'selected_variant': variant, 'default_folds': folds, 'dataset': ds, 'citation': cite}
    dice = label_dice(ds, record['variants'][variant])
    bold, width = terminal_style(sys.stdout)
    _print(out, args.json, info_text(record, variant, ds, folds, cite, dice, bold, width))


def _folds(values):
    return [f if f == 'all' else int(f) for f in values] if values else None


def _predict(args):
    from nnunetv2.hub.client import predict
    predict(args.name, args.i, args.o, variant=args.variant, folds=_folds(args.f),
            tta=args.tta, step_size=args.step_size, revision=args.revision, device=args.device,
            save_probabilities=args.save_probabilities, classic=args.classic, num_processes_preprocessing=args.npp,
            num_processes_segmentation_export=args.nps, registry=args.registry)


def _download(args):
    from nnunetv2.hub.client import default_folds, download, load_index, resolve
    record, variant = resolve(load_index(args.registry), args.name, args.variant, args.revision)
    folds = _folds(args.f) or default_folds(record, variant)
    print(download(record, variant, folds, local_dir=args.to))


SKILL_NAME = 'nnunet-model-hub'
# Where AI agents read user-level skills (Agent Skills standard: one folder per skill with a SKILL.md). ~/.agents/skills
# is the shared folder of the standard; Codex reads it, and Gemini CLI, GitHub Copilot, Cursor and OpenCode read it next
# to their own folder (each tool's documentation).
SKILL_TARGETS = {
    'claude': ('~/.claude/skills', 'Claude Code'),
    'codex': ('~/.agents/skills', 'OpenAI Codex'),
    'gemini': ('~/.gemini/skills', 'Gemini CLI'),
    'copilot': ('~/.copilot/skills', 'GitHub Copilot (VS Code agent mode, Copilot CLI)'),
    'cursor': ('~/.cursor/skills', 'Cursor'),
    'opencode': ('~/.config/opencode/skills', 'OpenCode'),
    'agents': ('~/.agents/skills', 'the shared folder: Codex, Gemini CLI, GitHub Copilot, Cursor, OpenCode'),
}
SKILL_ALL = ('claude', 'agents')  # together read by every tool above


def skill_file() -> str:
    """The agent skill for using the hub (SKILL.md), shipped with nnU-Net."""
    import os
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'skill', SKILL_NAME, 'SKILL.md')


def _pick_skill_targets() -> list:
    names = list(SKILL_TARGETS) + ['all']
    print('Install the nnU-Net hub skill for which agents?')
    for i, n in enumerate(names, 1):
        folder, who = SKILL_TARGETS[n] if n != 'all' else ('', f'{" + ".join(SKILL_ALL)}: every tool above')
        print(f'  {i}  {n:9s} {who:72s} {folder}')
    try:
        answer = input(f'Numbers or names, separated by spaces or commas [{" ".join(SKILL_ALL)}]: ').strip()
    except EOFError:  # no input after all: on Windows, NUL as stdin claims to be a terminal
        raise SystemExit(f'name the agents: --install {" ".join(SKILL_TARGETS)} or all')
    picked = []
    for a in answer.replace(',', ' ').split() or list(SKILL_ALL):
        name = names[int(a) - 1] if a.isdigit() and 1 <= int(a) <= len(names) else a
        if name not in names:
            raise SystemExit(f'unknown choice {a!r}')
        picked.append(name)
    return picked


def _skill(args):
    import os
    import shutil
    import sys
    if args.install is None and args.dir is None:
        with open(skill_file(), encoding='utf-8') as f:
            print(f.read())
        return
    targets = list(args.install or [])
    if args.install is not None and not targets:
        if not sys.stdin.isatty():
            raise SystemExit(f'name the agents: --install {" ".join(SKILL_TARGETS)} or all')
        targets = _pick_skill_targets()
    unknown = [t for t in targets if t not in SKILL_TARGETS and t != 'all']
    if unknown:
        raise SystemExit(f'unknown agent {unknown}; choose from {", ".join(SKILL_TARGETS)} or all')
    expanded = [t for x in targets for t in (SKILL_ALL if x == 'all' else (x,))]
    folders = [os.path.expanduser(SKILL_TARGETS[t][0]) for t in expanded] + ([os.path.expanduser(args.dir)]
                                                                            if args.dir else [])
    for folder in dict.fromkeys(folders):
        target = os.path.join(folder, SKILL_NAME)
        os.makedirs(target, exist_ok=True)
        shutil.copyfile(skill_file(), os.path.join(target, 'SKILL.md'))
        print(f'installed {os.path.join(target, "SKILL.md")}')
    print('Agents that are already running may need a restart (or their reload command) to see it.')


def _view(args):
    import json
    import os
    from nnunetv2.hub.view import label_names_from, render_3d, render_views, summary_text
    window = args.window
    if ',' in window:
        window = tuple(float(v) for v in window.split(','))
    output = args.o
    if output is None:
        from nnunetv2.hub.client import strip_ending
        trunc = strip_ending(args.segmentation)
        suffix = ('_' + '_'.join(map(str, args.at)) if args.at else '') + (f'_label{args.label}' if args.label else '')
        output = f'{trunc}_view{"3d" if args.three_d else ""}{suffix}.png'
        if not os.access(os.path.dirname(os.path.abspath(output)), os.W_OK):
            output = os.path.basename(output)
    names = label_names_from(args.segmentation, args.model)
    if args.three_d:
        summary = render_3d(args.image, args.segmentation, output, at=args.at, label=args.label, window=window,
                            crop=args.crop, names=names, opacity=args.opacity)
    else:
        summary = render_views(args.image, args.segmentation, output, at=args.at, label=args.label, window=window,
                               style=args.style, crop=args.crop, names=names)
    print(json.dumps(summary, indent=1) if args.json else summary_text(summary))


def _cache(args):
    import shutil
    from nnunetv2.hub.client import CACHE_DIR
    if args.action == 'dir':
        print(CACHE_DIR)
    elif args.action == 'rm':
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        print(f'removed {CACHE_DIR}')


def main():
    parser = argparse.ArgumentParser(prog='nnUNetv2_hub', description='nnU-Net model hub')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('package', help='Turn trained models of a dataset into a folder ready for upload. The first run '
                                       'writes dataset.yaml and hub.yaml templates into the output folder; fill in '
                                       'every TODO and run it again.')
    p.add_argument('-d', required=True, help='dataset name or id')
    p.add_argument('-o', required=True, help='output folder (becomes the root of the model repo)')
    p.add_argument('--variants', nargs='+', default=None,
                   help='trainer__plans__configuration folders to package. Default: every variant with a complete '
                        '5-fold cross-validation')
    p.add_argument('--keep-fp32', action='store_true',
                   help='store all weights in fp32. By default the weights of conv and linear layers are stored in '
                        'fp16 when that gives bitwise identical GPU predictions, which halves the files')
    p.add_argument('--device', default=None, help='device for the fp16 check (default: cuda if available)')
    p.add_argument('--fold-all-only', action='store_true',
                   help='for models without a cross-validation (e.g. a release model trained on all cases): package '
                        'only fold_all of each variant, without splits and validation results. The cards say that '
                        'there is no CV Dice, and the model can only be registered as a dataset of its own')
    p.add_argument('--private-data', action='store_true',
                   help='the model was trained on non-public data: the complete 5-fold cross-validation is required and '
                        'checked as usual. Writes the dataset.yaml template for non-public data, which asks who allowed '
                        'publishing the model and whether the cross-validation predictions (with case identifiers, '
                        'per-case results and splits) are published or only the results averaged over the cases')
    p.set_defaults(func=_package)

    u = sub.add_parser('upload', help='Upload a packaged folder to a Hugging Face model repo')
    u.add_argument('folder')
    u.add_argument('--repo-id', required=True, help='e.g. YOUR_NAME/nnUNet_kits2019 (nnUNet_<short name>)')
    u.add_argument('--public', action='store_true', help='create the repo public (default: private)')
    u.add_argument('-m', '--message', default=None, help='commit message')
    u.add_argument('--register', action='store_true', help='also add the model to the registry (see register)')
    u.add_argument('--collection', default=None,
                   help='also add the repo to this collection of the MIC-DKFZ org, e.g. "nnU-Net Model Hub"')
    u.add_argument('--registry', default=DEFAULT_REGISTRY, help=f'registry repo (default {DEFAULT_REGISTRY})')
    u.set_defaults(func=_upload)

    r = sub.add_parser('register', help='Add an uploaded model repo, pinned to a commit, to the registry. Official '
                                        '(MIC-DKFZ) models are committed directly, others open a pull request')
    r.add_argument('--repo-id', required=True)
    r.add_argument('--revision', default=None, help='commit to pin (default: current head)')
    r.add_argument('--registry', default=DEFAULT_REGISTRY, help=f'registry repo (default {DEFAULT_REGISTRY})')
    r.add_argument('--pr', action='store_true', help='open a pull request even for official models')
    r.add_argument('--update-dataset', action='store_true',
                   help="replace the registry's dataset.yaml of this dataset with the model's (corrections)")
    r.set_defaults(func=_register)

    b = sub.add_parser('build-index', help='Regenerate index.json and the dataset cards of the registry')
    b.add_argument('--registry', default=DEFAULT_REGISTRY, help=f'registry repo (default {DEFAULT_REGISTRY})')
    b.set_defaults(func=_build_index)

    s = sub.add_parser('search', help='Search the hub, best matches first. All filters are optional; without any, '
                                      'every model is listed. --json adds the CV Dice of the matched labels')
    s.add_argument('text', nargs='*', help='words that must occur (as the start of a word) in the dataset name, '
                                           'description, labels or channels, e.g. liver tumor CT')
    s.add_argument('--label', default=None)
    s.add_argument('--modality', default=None, help='CT, MRI, PET, US, X-ray, micro-CT, EM, ... (what the inputs '
                   'actually are; for datasets without that record, guessed from the channel names)')
    s.add_argument('--channel', default=None, help='input channel name as the model calls it, e.g. CT, T1, FLAIR, ADC')
    s.add_argument('--license', default=None, help='substring of the weights license, e.g. CC-BY-SA')
    s.add_argument('--commercial', action='store_true', help='only weights licenses without NC')
    s.add_argument('--json', action='store_true')
    s.add_argument('--registry', default=DEFAULT_REGISTRY)
    s.set_defaults(func=_search)

    name_help = ('short name of a dataset (msd-hippocampus), full dataset name, dataset number, or a model repo id '
                 '(user/model). A dataset uses its best model')
    i = sub.add_parser('info', help='What a model expects, predicts and how well, and which variant and folds it runs')
    i.add_argument('name', help=name_help)
    i.add_argument('--variant', default=None, help='any unique part of a variant name, e.g. ResEncUNetL')
    i.add_argument('--json', action='store_true')
    i.add_argument('--registry', default=DEFAULT_REGISTRY)
    i.set_defaults(func=_info)

    pr = sub.add_parser('predict', help='Predict with a hub model (downloads what it needs)')
    pr.add_argument('name', help=name_help)
    pr.add_argument('-i', nargs='+', required=True,
                    help='a folder, or files. Single-channel models: any files with the model\'s file ending. '
                         'Multi-channel models: one case as one file per channel in channel order, or a folder in '
                         'nnU-Net naming (CASE_0000.nii.gz, ...)')
    pr.add_argument('-o', required=True, help='a file name (one case) or a folder')
    pr.add_argument('--variant', default=None, help='any unique part of a variant name, e.g. ResEncUNetL')
    pr.add_argument('-f', nargs='+', default=None, help='folds, overrides the default (fold_all, else 0-4)')
    pr.add_argument('--tta', action='store_true',
                    help='test-time mirroring: up to 8 forward passes per patch instead of 1. Slightly better '
                         'results, up to 8x slower. Best results: --tta -f 0 1 2 3 4')
    pr.add_argument('-step_size', type=float, default=0.5)
    pr.add_argument('--revision', default=None, help='model commit to use instead of the registered one')
    pr.add_argument('-device', default=None, help='cuda, cpu or mps. Default: cuda if available, else mps, else cpu')
    pr.add_argument('--save_probabilities', action='store_true',
                    help='also write the probabilities (.b2nd with the streaming predictor, .npz with --classic)')
    pr.add_argument('--classic', action='store_true',
                    help='use nnUNetPredictor instead of the streaming predictor. With --tta and -f FOLD it '
                         'reproduces that fold\'s uploaded cross-validation predictions bit for bit; needs more '
                         'memory for many classes / large images')
    pr.add_argument('-npp', type=int, default=_getDefaultValue('nnUNet_npp', int, 3),
                    help='processes for preprocessing. Default: 3, or the environment variable nnUNet_npp if it is set')
    pr.add_argument('-nps', type=int, default=_getDefaultValue('nnUNet_nps', int, 3),
                    help='processes for segmentation export. Default: 3, or the environment variable nnUNet_nps if it '
                         'is set')
    pr.add_argument('--registry', default=DEFAULT_REGISTRY)
    pr.set_defaults(func=_predict)

    dl = sub.add_parser('download', help='Download a model (e.g. for offline machines); prints the model folder, '
                                         'which also works with nnUNetv2_predict_from_modelfolder')
    dl.add_argument('name', help=name_help)
    dl.add_argument('--variant', default=None)
    dl.add_argument('-f', nargs='+', default=None)
    dl.add_argument('--revision', default=None)
    dl.add_argument('--to', default=None, help='plain folder instead of the hub cache')
    dl.add_argument('--registry', default=DEFAULT_REGISTRY)
    dl.set_defaults(func=_download)

    sk = sub.add_parser('skill', help='Print the agent skill (SKILL.md) that teaches AI agents to use the hub, or '
                                      'install it for your agents')
    sk.add_argument('--install', nargs='*', default=None, metavar='AGENT',
                    help=f'install it for these agents: {", ".join(SKILL_TARGETS)}, or all ({" + ".join(SKILL_ALL)}, '
                         f'read by every listed tool). Without names it asks which')
    sk.add_argument('--dir', default=None, help=f'also install it into this skills folder (any other agent); it '
                                                f'goes to DIR/{SKILL_NAME}/SKILL.md')
    sk.set_defaults(func=_skill)

    v = sub.add_parser('view', help='Draw a segmentation over its image in axial, coronal and sagittal view (one PNG) '
                                    'and print where each label is. Meant for checking results by eye, also by agents')
    v.add_argument('image', help='the image (for multi-channel models one channel, e.g. CASE_0000.nii.gz)')
    v.add_argument('segmentation', help='label map on the grid of the image, e.g. a prediction')
    v.add_argument('-o', default=None, help='PNG to write. Default: next to the segmentation, <name>_view[...].png')
    v.add_argument('--at', nargs=3, type=int, default=None, metavar=('I', 'J', 'K'),
                   help='point to show, in voxel indices of the image file (the numbers on the axes). Default: per '
                        'axis the slice that shows most of the labels')
    v.add_argument('--label', type=int, default=None, help='choose the point (and --crop) by this label value only. '
                                                           'With --3d: this label in color, the others gray and '
                                                           'see-through')
    v.add_argument('--crop', nargs='?', const=20.0, type=float, default=None, metavar='MM',
                   help='zoom to the labels (or --label) plus this margin in mm (default 20)')
    v.add_argument('--window', default='auto', help='auto (CT soft tissue, else percentiles), soft, lung, bone, brain '
                                                   'or LOW,HIGH')
    v.add_argument('--style', choices=['fill', 'contour'], default='fill',
                   help='fill the labels, or draw only their outlines (to judge boundaries). 2D only')
    v.add_argument('--3d', dest='three_d', action='store_true',
                   help='instead: the labels as 3D surfaces with the three image slices through the same point, '
                        'seen from the front, the left, the top and obliquely (takes longer). Default output '
                        '<name>_view3d[...].png')
    v.add_argument('--opacity', type=float, default=None,
                   help='with --3d: opacity of the labels. Default 0.65 (see-through, so that labels inside others '
                        'show), 1 (solid) with --label')
    v.add_argument('--model', default=None, help='hub model for the label names. Default: the one in the '
                                                 'provenance file of the prediction')
    v.add_argument('--json', action='store_true', help='print the summary as JSON')
    v.set_defaults(func=_view)

    c = sub.add_parser('cache', help='Where downloaded models are kept (dir), or delete them all (rm)')
    c.add_argument('action', choices=['dir', 'rm'])
    c.set_defaults(func=_cache)

    args = parser.parse_args()
    from nnunetv2.hub.client import HubError
    try:
        args.func(args)
    except HubError as e:  # an expected problem (unknown name, missing trainer, ...); the message says what to do
        sys.exit(f'nnUNetv2_hub {args.command}: {e}')


if __name__ == '__main__':
    main()
