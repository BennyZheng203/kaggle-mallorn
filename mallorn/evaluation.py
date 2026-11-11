"""Scoring for cross-validated TDE predictions.

A *run* is the cross-validated output of one model: 'oof', its out-of-fold
P(TDE) for every development object (a Series), and 'test', its P(TDE) for the
hold-out objects averaged over the fold models (an array).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

SEED = 42


def best_f1_threshold(y_true, proba) -> tuple[float, float]:
    """The cut on P(TDE) that maximises F1, and that F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def summarise(run: dict, y_dev: pd.Series, y_test: pd.Series, folds: list) -> dict:
    """Threshold chosen on the out-of-fold predictions; F1 and PR-AUC out-of-fold, per fold and on the hold-out."""
    threshold, oof_f1 = best_f1_threshold(y_dev, run["oof"])
    fold_f1 = [f1_score(y_dev.iloc[va], run["oof"].iloc[va] >= threshold) for _, va in folds]
    fold_ap = [average_precision_score(y_dev.iloc[va], run["oof"].iloc[va]) for _, va in folds]
    return {
        "threshold": threshold,
        "CV F1 (pooled)": oof_f1,
        "CV F1 (fold mean)": float(np.mean(fold_f1)),
        "CV F1 (fold std)": float(np.std(fold_f1)),
        "CV PR-AUC": average_precision_score(y_dev, run["oof"]),
        "CV PR-AUC (fold std)": float(np.std(fold_ap)),
        "test F1": f1_score(y_test, run["test"] >= threshold),
        "test PR-AUC": average_precision_score(y_test, run["test"]),
    }


def fold_scores(run: dict, y_dev: pd.Series, folds: list) -> np.ndarray:
    """PR-AUC of each validation fold, for paired comparisons between runs on the same folds."""
    return np.array([average_precision_score(y_dev.iloc[va], run["oof"].iloc[va]) for _, va in folds])


def corrected_ttest(differences, test_fraction: float = 0.1) -> tuple[float, float]:
    """Corrected resampled t-test for paired per-fold score differences to reduce overconfidence seen in regular t-tests.

    Cross-validation folds share most of their training data, so the variance
    of the differences is inflated by (1/k + n_validation/n_training).
    Returns (t, two-sided p).
    """
    differences = np.asarray(differences, dtype=float)
    k = len(differences)
    variance = np.var(differences, ddof=1) * (1 / k + test_fraction / (1 - test_fraction))
    t = float(np.mean(differences) / np.sqrt(variance)) if variance > 0 else 0.0
    return t, float(2 * stats.t.sf(abs(t), df=k - 1))
