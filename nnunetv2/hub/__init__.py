"""
nnU-Net model hub: finding and running pretrained nnU-Net models, and packaging, uploading and registering them.

A hub model is a trained nnU-Net model with a full 5-fold cross-validation, laid out like nnUNet_results so the
regular predictor can run it. Next to the model files a repo holds two small hand-filled files: `dataset.yaml`
(facts about the training data: source, license, label names, changes made to the data) and `hub.yaml` (facts about
the model: weights license, recommended variant). See nnunetv2/hub/metadata.py.
"""


def load(name: str, **kwargs):
    """A hub model ready to predict, kept in memory until close(); see nnunetv2.hub.client.HubModel."""
    from nnunetv2.hub.client import load as _load
    return _load(name, **kwargs)
