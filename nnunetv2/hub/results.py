"""
Cross-validation results of hub models.

The pooled CV summary is computed from the per-case entries of the folds' validation/summary.json files. That gives
the same numbers as nnUNetv2_accumulate_crossval_results (which re-evaluates the copied predictions against the
ground truth) without needing the ground truth, so anyone holding the model folder can recompute it.

Ranking metric: the mean Dice over the foreground labels (or regions), like nnU-Net's foreground_mean, except that
labels that occur in no reference case are skipped, for example a label that exists in dataset.json but never occurs
in the data. nnU-Net's own foreground_mean is NaN for those (or, if a model predicts such a label somewhere, counts it
as 0), which would make models unrankable or rank them on different labels.
"""
import os
from typing import List, Optional

import numpy as np

# How the cards explain ranking_dice of the pooled summary. Keep in sync with pool_summaries / ranking_dice and with
# nnU-Net's per-case Dice (nnunetv2.evaluation.evaluate_predictions: NaN if the label is in neither image).
CV_DICE_DEFINITION = (
    "**CV Dice** is nnU-Net's cross-validation Dice. The validation predictions of all 5 folds are pooled, so every "
    "training case counts once. For each label (or region), Dice is computed per case and averaged over the cases: a "
    "case where the label is in neither the reference nor the prediction is left out, and a case where it is "
    "predicted but absent from the reference counts as 0. CV Dice is the mean of these per-label values (labels that "
    "occur in no reference case are skipped), so small and rare labels count as much as large ones. It is not "
    "comparable with challenge metrics such as lesion-wise Dice.")


def cv_dice_text(value: Optional[float]) -> str:
    """CV Dice for display. None: the model has no cross-validation, or no label occurs in any reference case."""
    return 'n/a' if value is None else f'{value:.4f}'


def case_id(summary_entry: dict, file_ending: str) -> str:
    name = os.path.basename(summary_entry['prediction_file'])
    if not name.endswith(file_ending):
        raise ValueError(f'{name} does not end with the dataset file ending {file_ending}')
    return name[:-len(file_ending)]


def pool_summaries(summaries: List[dict]) -> dict:
    """Pooled summary of several folds' summary.json contents (as loaded with load_json)."""
    cases = [c for s in summaries for c in s['metric_per_case']]
    labels = list(cases[0]['metrics'].keys())
    metrics = list(cases[0]['metrics'][labels[0]].keys())
    means = {}
    for label in labels:
        means[label] = {}
        for m in metrics:
            values = [c['metrics'][label][m] for c in cases]
            values = [np.nan if v is None else v for v in values]
            means[label][m] = np.nanmean(values) if not all(np.isnan(v) for v in values) else np.nan
    foreground_mean = {m: np.mean([means[label][m] for label in labels]) for m in metrics}
    result = {'metric_per_case': cases, 'mean': means, 'foreground_mean': foreground_mean}
    from nnunetv2.utilities.json_export import recursive_fix_for_json_export
    recursive_fix_for_json_export(result)
    return result


def ranking_dice(summary: dict) -> Optional[float]:
    """Mean Dice over the labels that occur in at least one reference case. None if no label does."""
    cases = summary['metric_per_case']
    values = [m['Dice'] for label, m in summary['mean'].items()
              if any(c['metrics'][label].get('n_ref', 1) for c in cases)]  # n_ref: reference voxels of the label
    values = [v for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(values)) if values else None


def without_cases(summary: dict) -> dict:
    """
    The summary without its per-case entries: the means per label and over the labels, and the number of cases. What
    is published for models trained on non-public data, where case identifiers and per-case values stay private.
    """
    return {'mean': summary['mean'], 'foreground_mean': summary['foreground_mean'],
            'num_cases': len(summary['metric_per_case'])}


def strip_paths(summary: dict) -> dict:
    """The summary with prediction_file and reference_file reduced to file names (they hold absolute paths)."""
    for c in summary['metric_per_case']:
        for k in ('prediction_file', 'reference_file'):
            if k in c:
                c[k] = os.path.basename(c[k])
    return summary
