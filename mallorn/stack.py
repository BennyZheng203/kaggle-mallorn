"""The TDE classifier: a random forest, an MLP and the coupled SVM, stacked.

- **Random forest**: 1,000 trees, leaves of at least 2 objects, sqrt(n)
  features per split, class weights balanced in each bootstrap sample.
- **MLP**: two hidden layers of 64 and 32 ReLU units, L2 penalty 0.01, on
  mean-imputed features rank-transformed to a standard normal (quantile
  scaling, which tames the heavy-tailed features).
- **SVM**: the coupled one-vs-one SVM of `mallorn.svm` (C = 10).
- **Meta-learner**: a logistic regression on the standardised log-odds of the
  three models' P(TDE). It is fitted on out-of-fold probabilities from an
  inner 5-fold split, so it never learns from a probability a model made for
  one of its own training objects.
- **Cut**: the meta-learner is cross-fitted on the same split (fitted on 4/5
  of the out-of-fold probabilities, applied to the other 1/5), and the cut on
  the stacked P(TDE) that maximises F1 on those is kept for `predict`.

    python -m mallorn.stack    # fit on every labelled object and write the test submission
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from mallorn.data import PROCESSED_DIR, RAW_DIR
from mallorn.evaluation import SEED, best_f1_threshold
from mallorn.svm import CoupledSVMClassifier, class_group

MLP_PARAMS = {"hidden_layer_sizes": (64, 32), "activation": "relu", "solver": "adam", "alpha": 0.01, "max_iter": 600}
NON_FEATURES = ["SpecType", "target", "error", "Z_err"]


def base_models(groups: pd.Series, seed: int = SEED, n_jobs: int = 1) -> dict[str, Callable]:
    """Factories of the three base models; `groups` maps object_id to class group, for the SVM."""
    return {
        "Random forest": lambda: RandomForestClassifier(
            n_estimators=1000, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample",
            random_state=seed, n_jobs=n_jobs),
        "MLP": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", QuantileTransformer(output_distribution="normal", random_state=seed)),
            ("net", MLPClassifier(**MLP_PARAMS, random_state=seed)),
        ]),
        "SVM": lambda: CoupledSVMClassifier(groups, C=10.0),
    }


def logit(p, eps: float = 1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class StackedLogistic:
    """Meta-learner: logistic regression on the standardised log-odds of the base models' probabilities.

    The log-odds put every base model on the scale a logistic regression is
    linear in, and standardising them makes the coefficients comparable
    weights.
    """

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, P: pd.DataFrame, y: pd.Series) -> "StackedLogistic":
        self.columns_ = list(P.columns)
        Z = logit(P.to_numpy(dtype=float))
        self.scaler_ = StandardScaler().fit(Z)
        self.model_ = LogisticRegression(C=self.C, max_iter=1000).fit(self.scaler_.transform(Z), y)
        return self

    def predict_proba(self, P: pd.DataFrame) -> np.ndarray:
        Z = logit(P[self.columns_].to_numpy(dtype=float))
        return self.model_.predict_proba(self.scaler_.transform(Z))

    @property
    def coefficients(self) -> pd.Series:
        return pd.Series(self.model_.coef_[0], index=self.columns_)


class TreeStack:
    """The stacked classifier: `fit(X, y)`, `predict_proba(X)[:, 1]` = P(TDE), `predict(X)` = 0/1.

    After `fit`: `models_` (each base model fitted on all of X), `meta_`,
    `base_oof_` (the base models' out-of-fold P(TDE)), `oof_` (the cross-fitted
    stacked P(TDE)), `threshold_` and `f1_` (the F1 at that cut on `oof_`).
    `models` replaces the three base models (e.g. in tests).
    """

    def __init__(self, groups: pd.Series, n_inner: int = 5, seed: int = SEED, n_jobs: int = 1,
                 models: dict[str, Callable] | None = None):
        self.groups, self.n_inner, self.seed, self.n_jobs, self.models = groups, n_inner, seed, n_jobs, models

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TreeStack":
        factories = self.models or base_models(self.groups, self.seed, self.n_jobs)
        splits = list(StratifiedKFold(self.n_inner, shuffle=True, random_state=self.seed).split(X, y))
        oof = pd.DataFrame(np.nan, index=X.index, columns=list(factories))
        for name, factory in factories.items():
            for fit_idx, out_idx in splits:
                model = factory().fit(X.iloc[fit_idx], y.iloc[fit_idx])
                oof.iloc[out_idx, oof.columns.get_loc(name)] = model.predict_proba(X.iloc[out_idx])[:, 1]
        self.models_ = {name: factory().fit(X, y) for name, factory in factories.items()}
        self.meta_ = StackedLogistic().fit(oof, y)

        crossfit = pd.Series(np.nan, index=X.index)
        for fit_idx, out_idx in splits:
            meta = StackedLogistic().fit(oof.iloc[fit_idx], y.iloc[fit_idx])
            crossfit.iloc[out_idx] = meta.predict_proba(oof.iloc[out_idx])[:, 1]
        self.base_oof_, self.oof_ = oof, crossfit
        self.threshold_, self.f1_ = best_f1_threshold(y, crossfit)
        return self

    def base_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Each base model's P(TDE), from its fit on all training objects."""
        return pd.DataFrame({name: model.predict_proba(X)[:, 1] for name, model in self.models_.items()},
                            index=X.index)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.meta_.predict_proba(self.base_proba(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)


def cross_validate_stack(X_dev: pd.DataFrame, y_dev: pd.Series, X_test: pd.DataFrame, folds: list,
                         groups: pd.Series, n_jobs: int = -1) -> dict[str, dict]:
    """A run (`oof`, `test`) for each base model alone and for the stack, the folds fitted in parallel.

    The base models' runs come from the stack's own fits on all of each fold's
    training part, so every variant is scored on the same models.
    """
    def one_fold(fit_idx, val_idx):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            stack = TreeStack(groups).fit(X_dev.iloc[fit_idx], y_dev.iloc[fit_idx])
        parts = []
        for X_part in (X_dev.iloc[val_idx], X_test):
            proba = stack.base_proba(X_part)
            parts.append(proba.assign(Stack=stack.meta_.predict_proba(proba)[:, 1]))
        return parts

    results = Parallel(n_jobs=n_jobs)(delayed(one_fold)(fit_idx, val_idx) for fit_idx, val_idx in folds)
    runs = {}
    for variant in results[0][0].columns:
        oof = pd.Series(np.nan, index=X_dev.index)
        test = np.zeros(len(X_test))
        for (_, val_idx), (validation, testing) in zip(folds, results):
            oof.iloc[val_idx] = validation[variant].to_numpy()
            test += testing[variant].to_numpy() / len(folds)
        runs[variant] = {"oof": oof, "test": test}
    return runs


def load_features(processed_dir=PROCESSED_DIR) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Training features, labels, class groups, and the test features in the same columns."""
    features = pd.read_parquet(processed_dir / "features_train.parquet")
    X = features.drop(columns=NON_FEATURES, errors="ignore").replace([np.inf, -np.inf], np.nan)
    y = features["target"].astype(int)
    groups = features["SpecType"].map(class_group)
    X_test = pd.read_parquet(processed_dir / "features_test.parquet")[X.columns].replace([np.inf, -np.inf], np.nan)
    return X, y, groups, X_test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit the stack on all labelled objects and write the submission.")
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "submissions" / "rf_mlp_svm_stack.csv")
    args = parser.parse_args(argv)
    X, y, groups, X_test = load_features()
    sample = pd.read_csv(RAW_DIR / "sample_submission.csv")
    if set(sample["object_id"]) != set(X_test.index):
        raise ValueError("the test features and the sample submission list different objects")

    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        stack = TreeStack(groups, n_jobs=-1).fit(X, y)
    print(f"fitted on {len(y)} objects ({y.sum()} TDEs) in {(time.perf_counter() - start) / 60:.1f} min")
    print(f"cross-fitted training PR-AUC {average_precision_score(y, stack.oof_):.3f}, "
          f"F1 {stack.f1_:.3f} at P(TDE) >= {stack.threshold_:.3f}; weights {stack.meta_.coefficients.round(2).to_dict()}")

    proba = pd.Series(stack.predict_proba(X_test)[:, 1], index=X_test.index).loc[sample["object_id"]]
    submission = sample[["object_id"]].assign(prediction=(proba >= stack.threshold_).astype(int).to_numpy())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out, index=False)
    proba.rename("p_tde").to_csv(args.out.with_name(f"{args.out.stem}_probabilities.csv"))
    print(f"{args.out}: {len(submission)} objects, {submission['prediction'].sum()} predicted TDEs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
