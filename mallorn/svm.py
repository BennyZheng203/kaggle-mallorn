"""The coupled SVM: a one-vs-one RBF SVM on the five class groups, turned into P(TDE).

1. The features are rank-normalised (`RankNormal`): each is mapped through its
   empirical quantiles onto a standard normal and standardised, missing values
   become 0 with a 0/1 `<name>_missing` column, so long tails and gaps cannot
   dominate the kernel distances.
2. A one-vs-one SVM gives a decision value for every pair of class groups.
3. Each pair's decision values are Platt-calibrated (a logistic fit) on held-out
   values from an internal 5-fold split, giving r_ij = P(i | i or j), as libsvm
   does (implemented here because scikit-learn deprecates
   `SVC(probability=True)` from 1.9).
4. The r_ij are coupled into one probability per class group with the second
   method of Wu, Lin & Weng (2004), and the TDE one is the output.

C = 10 with gamma = "scale" won a nested search over C and gamma (notebook 06
on the `mallorn-cnn` branch).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

CLASS_GROUPS = ["TDE", "AGN", "SN Ia", "SN II", "Other"]
MAX_MISSING = 0.3  # features missing for more objects than this are left out
MIN_UNIQUE = 10  # features with fewer distinct values (small counts) cannot be rank-normalised sensibly


def class_group(spec_type: str) -> str:
    """Merge the 16 spectroscopic types into 5 groups large enough to learn a boundary from."""
    if spec_type in ("TDE", "AGN"):
        return spec_type
    if spec_type.startswith("SN Ia"):
        return "SN Ia"
    if spec_type in ("SN II", "SN IIP", "SN IIb", "SN IIn"):
        return "SN II"
    return "Other"  # SLSN-I, SLSN-II, SN Ib, SN Ic, SN Ic-BL


def usable_columns(X: pd.DataFrame, max_missing: float = MAX_MISSING, min_unique: int = MIN_UNIQUE) -> list[str]:
    """Features that are mostly present and take enough distinct values to rank-normalise."""
    missing = X.isna().mean()
    return [c for c in X.columns if missing[c] <= max_missing and X[c].nunique() > min_unique]


class RankNormal(BaseEstimator, TransformerMixin):
    """Complete, scaled inputs for the SVM.

    The usable columns are rank-normalised and standardised, missing values are
    set to 0 (the feature's median), and a 0/1 column `<name>_missing` is added
    for every usable feature that had missing values in the fit data, so the
    fact that something was not measured is kept.
    """

    def __init__(self, random_state: int = 0):
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        self.columns_ = usable_columns(X)
        self.normaliser_ = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(X)),
                                               random_state=self.random_state).fit(X[self.columns_])
        Z = self.normaliser_.transform(X[self.columns_])
        self.mean_, self.scale_ = np.nanmean(Z, axis=0), np.nanstd(Z, axis=0)
        self.flagged_ = [c for c in self.columns_ if X[c].isna().any()]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = (self.normaliser_.transform(X[self.columns_]) - self.mean_) / self.scale_
        out = pd.DataFrame(np.nan_to_num(Z, nan=0.0), index=X.index, columns=self.columns_)
        flags = X[self.flagged_].isna().astype(float).add_suffix("_missing")
        return pd.concat([out, flags], axis=1)


def couple_pairwise(r: np.ndarray) -> np.ndarray:
    """Class probabilities from pairwise ones, by the second method of Wu, Lin & Weng (2004).

    `r[n, i, j]` is P(class i | class i or j) for object n (r[n, j, i] = 1 - r[n, i, j]).
    The coupled p minimises sum_i sum_{j != i} (r_ji p_i - r_ij p_j)^2 subject to
    sum_i p_i = 1, which is the linear system [[Q, 1], [1^T, 0]] [p, b] = [0, 1] with
    Q_ii = sum_{s != i} r_si^2 and Q_ij = -r_ji r_ij.
    """
    n, k, _ = r.shape
    off = ~np.eye(k, dtype=bool)
    rt = np.swapaxes(r, 1, 2)  # rt[n, i, j] = r[n, j, i]
    Q = np.where(off, -rt * r, 0.0)
    Q[:, np.arange(k), np.arange(k)] = np.sum(np.where(off, rt, 0.0) ** 2, axis=2)
    A = np.zeros((n, k + 1, k + 1))
    A[:, :k, :k], A[:, :k, k], A[:, k, :k] = Q, 1.0, 1.0
    rhs = np.zeros((n, k + 1, 1))
    rhs[:, k] = 1.0
    p = np.clip(np.linalg.solve(A, rhs)[:, :k, 0], 0.0, None)
    return p / p.sum(axis=1, keepdims=True)


class CoupledProbabilities:
    """One probability per class group from Platt-calibrated, coupled one-vs-one SVMs."""

    def __init__(self, C: float = 10.0, n_calibration: int = 5, random_state: int = 0):
        self.C, self.n_calibration, self.random_state = C, n_calibration, random_state

    def _svm(self) -> SVC:
        return SVC(C=self.C, gamma="scale", class_weight="balanced", decision_function_shape="ovo")

    def fit(self, X: pd.DataFrame, groups: pd.Series):
        self.scaler_ = RankNormal().fit(X)
        Z, labels = self.scaler_.transform(X), groups.to_numpy()
        self.svm_ = self._svm().fit(Z, labels)
        self.classes_ = self.svm_.classes_
        self.pairs_ = [(i, j) for i in range(len(self.classes_)) for j in range(i + 1, len(self.classes_))]

        held_out = np.zeros((len(Z), len(self.pairs_)))
        splits = StratifiedKFold(self.n_calibration, shuffle=True, random_state=self.random_state)
        for inner_fit, inner_out in splits.split(Z, labels):
            held_out[inner_out] = self._svm().fit(Z.iloc[inner_fit], labels[inner_fit]).decision_function(Z.iloc[inner_out])
        # Platt scaling per pair, on the objects of those two classes only. Positive values favour class i.
        self.platt_ = []
        for column, (i, j) in enumerate(self.pairs_):
            in_pair = np.isin(labels, self.classes_[[i, j]])
            platt = LogisticRegression(C=1e4).fit(held_out[in_pair, column:column + 1], labels[in_pair] == self.classes_[i])
            self.platt_.append(platt)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        decision = self.svm_.decision_function(self.scaler_.transform(X))
        k = len(self.classes_)
        r = np.full((len(X), k, k), 0.5)
        for column, ((i, j), platt) in enumerate(zip(self.pairs_, self.platt_)):
            r_ij = platt.predict_proba(decision[:, column:column + 1])[:, 1]
            r[:, i, j], r[:, j, i] = r_ij, 1 - r_ij
        return couple_pairwise(r)


class CoupledSVMClassifier:
    """`CoupledProbabilities` as a TDE classifier: `fit(X, y)` / `predict_proba(X)[:, 1]` = P(TDE).

    It is trained on the class groups, looked up in `groups` (object_id to group) for the training objects.
    """

    def __init__(self, groups: pd.Series, C: float = 10.0, random_state: int = 0):
        self.groups, self.C, self.random_state = groups, C, random_state

    def fit(self, X: pd.DataFrame, y: pd.Series):
        labels = self.groups.reindex(X.index)
        if labels.isna().any() or not ((labels == "TDE").to_numpy() == (np.asarray(y) == 1)).all():
            raise ValueError("`groups` must give every training object's class group, consistent with y")
        self.svm_ = CoupledProbabilities(C=self.C, random_state=self.random_state).fit(X, labels)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        tde = self.svm_.predict_proba(X)[:, list(self.svm_.classes_).index("TDE")]
        return np.column_stack([1 - tde, tde])
