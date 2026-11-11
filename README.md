# mallorn-kaggle TDE classifier

Classifies tidal disruption events (TDEs) in the mallorn-kaggle simulated LSST light curves (Magill et al. 2025).
Each light curve is fitted with a 2D Gaussian process, features are measured from it, and a stack of a random forest, an MLP and a coupled SVM predicts P(TDE).

The stack reached a public score of 0.7195 on the private leaderboard, beating out the top winner.


| Module | Contents |
| --- | --- |
| `mallorn/data.py` | Raw challenge files to clean, dust-corrected observation tables |
| `mallorn/features.py` | 2D Gaussian-process fit and the light-curve features |
| `mallorn/svm.py` | The coupled one-vs-one SVM and its rank-normal scaling |
| `mallorn/stack.py` | `TreeStack` (random forest + MLP + SVM, logistic meta-learner, F1 cut), cross-validation, the submission command |
| `mallorn/evaluation.py` | PR-AUC, F1 and the corrected resampled t-test |

## Setup

From the repository root, with Python 3.13 and [uv]

```bash
uv venv .venv --python 3.13
source .venv/bin/activate
uv pip install -r mallorn-kaggle/requirements.lock
uv pip install -e mallorn-kaggle --no-deps
```

## Data

The raw files are not in git.
Download them from the challenge on Kaggle and unpack them so that this folder holds `train_log.csv`, `test_log.csv`, `sample_submission.csv` and `split_01` to `split_20`:

```
mallorn-kaggle/data/mallorn-astronomical-classification-challenge/
```

Everything in `data/processed/` is rebuilt from it:

```bash
cd mallorn-kaggle
python -m mallorn.data        # observation tables
python -m mallorn.features    # features_train.parquet, features_test.parquet
```

## Predicting the test set

```bash
python -m mallorn.stack       # about 20 seconds on 10 cores
```

fits the stack on all 3,043 labelled objects and writes `data/processed/submissions/rf_mlp_svm_stack.csv` (`object_id,prediction`, 1 for a TDE) and the probabilities beside it.
An object is a TDE when its stacked P(TDE) is at least 0.32, which gives 388 TDEs in the test set.
The cut that maximises cross-validated F1 on the training set (about 0.245) is printed for comparison; `--threshold` sets a different cut.
`scripts/remote_run.sh` does everything above, for example on another machine:

```bash
cd mallorn-kaggle
nohup bash scripts/remote_run.sh > remote_run.log 2>&1 &
```
