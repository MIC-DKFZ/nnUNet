"""
`nnUNetv2_hub upload`: pushes a folder written by `nnUNetv2_hub package` to a Hugging Face model repo.

Repos are created private unless --public is given. Making a repo public later (in its settings on huggingface.co,
or HfApi.update_repo_settings(private=False)) keeps its commits, so revisions pinned while it was private stay valid.
"""
import os
from typing import Optional

from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json

from nnunetv2.hub import metadata as md

REQUIRED_FILES = ('README.md', 'model_info.json', 'dataset.yaml', 'hub.yaml')


def check_package(folder: str) -> dict:
    """Raises if `folder` is not a complete, filled-in package. Returns its model_info."""
    missing = [f for f in REQUIRED_FILES if not isfile(join(folder, f))]
    if missing:
        raise RuntimeError(f'{folder} is not a packaged hub model (missing {missing}). Run nnUNetv2_hub package first.')
    info = load_json(join(folder, 'model_info.json'))
    todos = md.todos(md.load_yaml(join(folder, 'dataset.yaml'))) + md.todos(md.load_yaml(join(folder, 'hub.yaml')))
    if todos:
        raise RuntimeError(f'{folder}: dataset.yaml / hub.yaml still have TODOs: {todos}')
    if info.get('preview') and not isfile(join(folder, info['preview']['file'])):
        raise RuntimeError(f'{folder}: model_info.json names a preview image that is missing')
    check_dataset_jsons(folder, info)
    return info


def check_dataset_jsons(folder: str, info: dict) -> None:
    """
    Raises unless every dataset.json in the package is the public version (only the allowed keys) and every checkpoint
    carries exactly that one in its init_args. Training copies hold internal notes that must not be published.
    """
    from nnunetv2.hub.package import CHECKPOINT
    from nnunetv2.utilities.checkpoints import find_checkpoint_file, load_checkpoint_file
    for v, d in info['variants'].items():
        vdir = join(folder, info['dataset'], v)
        dataset_json = load_json(join(vdir, 'dataset.json'))
        extra = md.public_dataset_json_problems(dataset_json)
        if extra:
            raise RuntimeError(f'{vdir}/dataset.json has keys that must not be published: {extra}. Package again.')
        for fold in d['folds']:
            ckpt = find_checkpoint_file(join(vdir, f'fold_{fold}', CHECKPOINT))
            if ckpt is None:
                raise RuntimeError(f'{vdir}/fold_{fold}: checkpoint missing')
            init_args = load_checkpoint_file(ckpt, keys=('init_args',)).get('init_args') or {}
            if 'dataset_json' in init_args and init_args['dataset_json'] != dataset_json:
                raise RuntimeError(f'{ckpt}: init_args.dataset_json is not the published dataset.json. Package '
                                   f'again.')


def folder_size(folder: str) -> int:
    return sum(os.path.getsize(join(root, f)) for root, _, files in os.walk(folder) for f in files)


def upload(folder: str, repo_id: str, public: bool = False, commit_message: Optional[str] = None,
           token: Optional[str] = None) -> str:
    """Uploads `folder` to `repo_id` (created if needed). Returns the URL of the new commit."""
    from huggingface_hub import HfApi

    info = check_package(folder)
    # the model card names the repo, which is only known now
    with open(join(folder, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(md.render_readme(md.load_yaml(join(folder, 'dataset.yaml')), md.load_yaml(join(folder, 'hub.yaml')),
                                 info, repo_id=repo_id))
    api = HfApi(token=token)
    url = api.create_repo(repo_id, repo_type='model', private=not public, exist_ok=True)
    print(f'Uploading {folder_size(folder) / 1e9:.2f} GB to {url} ({"public" if public else "private"} unless it '
          f'existed already)')
    commit = api.upload_folder(
        folder_path=folder, repo_id=repo_id, repo_type='model',
        commit_message=commit_message or f'{info["dataset"]}: {", ".join(sorted(info["variants"]))}')
    print(f'Done: {commit.commit_url}')
    return commit.commit_url
