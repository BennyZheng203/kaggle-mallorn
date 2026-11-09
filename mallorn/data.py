"""Load the MALLORN challenge data into one clean observation table per set.

The challenge ships each set (train, test) as a log file of object metadata
plus light curves spread over 20 split folders. `observations(kind)` joins
them into one long table, one row per observation:

    object_id, mjd, band, wavelength, flux, flux_err, snr, flux_raw, Z, EBV, split[, target]

Fluxes (uJy) are corrected for Milky Way dust the way the MALLORN demo
notebook does it: Fitzpatrick (1999) with R_V = 3.1 at each band's effective
wavelength, scaled by the object's E(B-V). Rows with no flux or no usable
error are dropped. The result is cached as Parquet under data/processed/.

    python -m mallorn.data          # build both caches and print a summary
    python -m mallorn.data --refresh
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from extinction import fitzpatrick99

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "mallorn-astronomical-classification-challenge"
PROCESSED_DIR = DATA_DIR / "processed"
KINDS = ("train", "test")

# LSST effective wavelengths (Angstrom), as in the MALLORN demo notebook (SVO Filter Profile Service).
BANDS = {"u": 3641.0, "g": 4704.0, "r": 6155.0, "i": 7504.0, "z": 8695.0, "y": 10056.0}
BAND_TYPE = pd.CategoricalDtype(list(BANDS), ordered=True)
R_V = 3.1

LIGHTCURVE_COLUMNS = {"object_id": "object_id", "Time (MJD)": "mjd", "Flux": "flux",
                      "Flux_err": "flux_err", "Filter": "band"}
LOG_COLUMNS = ["object_id", "Z", "Z_err", "EBV", "SpecType", "split", "target"]


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


def load_log(kind: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Object metadata. `SpecType` and `target` are only present for train."""
    _check_kind(kind)
    meta = pd.read_csv(Path(raw_dir) / f"{kind}_log.csv")
    meta = meta[[c for c in LOG_COLUMNS if c in meta.columns]]
    if meta["object_id"].duplicated().any():
        raise ValueError(f"{kind}_log.csv has duplicate object_ids")
    return meta


def split_names(raw_dir: Path = RAW_DIR) -> list[str]:
    """The split folders present in `raw_dir` ("split_01", ...)."""
    names = sorted(p.name for p in Path(raw_dir).glob("split_*") if p.is_dir())
    if not names:
        raise FileNotFoundError(f"no split_* folders in {raw_dir}")
    return names


def load_lightcurves(kind: str, splits: list[str] | None = None, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Raw observations from the split folders (all by default), with a `split` column."""
    _check_kind(kind)
    frames = []
    for split in splits or split_names(raw_dir):
        frame = pd.read_csv(Path(raw_dir) / split / f"{kind}_full_lightcurves.csv")
        frames.append(frame.rename(columns=LIGHTCURVE_COLUMNS).assign(split=split))
    return pd.concat(frames, ignore_index=True)


def extinction_coefficients() -> pd.Series:
    """A_lambda / E(B-V) per band: Fitzpatrick (1999) with R_V = 3.1."""
    wavelengths = np.array(list(BANDS.values()))
    return pd.Series(fitzpatrick99(wavelengths, R_V, R_V), index=list(BANDS))


def deextinct(obs: pd.DataFrame) -> pd.DataFrame:
    """Correct `flux` and `flux_err` for Milky Way dust using each row's `EBV`; keep `flux_raw`."""
    coeff = obs["band"].astype(str).map(extinction_coefficients()).to_numpy()
    factor = 10 ** (0.4 * coeff * obs["EBV"].to_numpy())
    return obs.assign(flux_raw=obs["flux"], flux=obs["flux"] * factor, flux_err=obs["flux_err"] * factor)


def clean(obs: pd.DataFrame) -> pd.DataFrame:
    """Drop unusable rows, add `snr` and `wavelength`, type `band`, sort by object and time."""
    unknown = set(obs["band"].dropna().unique()) - set(BANDS)
    if unknown:
        raise ValueError(f"unknown bands {sorted(unknown)}")
    no_flux = obs["flux"].isna()
    bad_err = ~no_flux & ~(obs["flux_err"] > 0)
    log.info("Dropping %d rows with no flux and %d with a missing or non-positive error (of %d)",
             no_flux.sum(), bad_err.sum(), len(obs))
    out = obs[~no_flux & ~bad_err].copy()
    out["band"] = out["band"].astype(BAND_TYPE)
    out["wavelength"] = out["band"].map(BANDS).astype(float)
    out["snr"] = out["flux"] / out["flux_err"]
    return out.sort_values(["object_id", "mjd", "band"], kind="stable").reset_index(drop=True)


def _join_metadata(obs: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    keep = ["object_id", "Z", "EBV"] + (["target"] if "target" in meta else [])
    joined = obs.merge(meta[keep + ["split"]].rename(columns={"split": "log_split"}),
                       on="object_id", how="left", validate="many_to_one", indicator=True)
    orphans = joined.loc[joined["_merge"] == "left_only", "object_id"].unique()
    if len(orphans):
        raise ValueError(f"{len(orphans)} objects have light curves but no log entry, e.g. {orphans[:3]}")
    misfiled = joined["split"] != joined["log_split"]
    if misfiled.any():
        raise ValueError(f"{misfiled.sum()} observations sit in a different split than their log entry")
    missing = set(meta["object_id"]) - set(obs["object_id"])
    if missing:
        raise ValueError(f"{len(missing)} logged objects have no light curve, e.g. {sorted(missing)[:3]}")
    return joined.drop(columns=["_merge", "log_split"])


def build_observations(kind: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load, join metadata, de-extinct and clean one set (no caching)."""
    obs = _join_metadata(load_lightcurves(kind, raw_dir=raw_dir), load_log(kind, raw_dir))
    obs = clean(deextinct(obs))
    columns = ["object_id", "mjd", "band", "wavelength", "flux", "flux_err", "snr", "flux_raw",
               "Z", "EBV", "split"] + (["target"] if "target" in obs else [])
    return obs[columns]


def cache_path(kind: str, processed_dir: Path = PROCESSED_DIR) -> Path:
    return Path(processed_dir) / f"observations_{kind}.parquet"


def observations(kind: str, refresh: bool = False, processed_dir: Path = PROCESSED_DIR,
                 raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """The clean observation table for `kind`, read from the Parquet cache when present."""
    _check_kind(kind)
    path = cache_path(kind, processed_dir)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    obs = build_observations(kind, raw_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    obs.to_parquet(path, index=False)
    return obs


def objects(kind: str, obs: pd.DataFrame | None = None, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """The log table indexed by object_id, with observation counts (total and per band)."""
    meta = load_log(kind, raw_dir).set_index("object_id")
    obs = observations(kind) if obs is None else obs
    per_band = obs.groupby(["object_id", "band"], observed=False).size().unstack("band")
    per_band.columns = [f"n_obs_{b}" for b in per_band.columns]
    counts = per_band.assign(n_obs=per_band.sum(axis=1))
    return meta.join(counts[["n_obs", *per_band.columns]]).fillna({c: 0 for c in counts}).astype(
        {c: int for c in counts})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the cached MALLORN observation tables.")
    parser.add_argument("--refresh", action="store_true", help="rebuild even if the cache exists")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for kind in KINDS:
        start = time.perf_counter()
        obs = observations(kind, refresh=args.refresh)
        meta = objects(kind, obs)
        line = (f"{kind}: {len(obs):,} observations of {obs['object_id'].nunique():,} objects "
                f"in {time.perf_counter() - start:.1f}s -> {cache_path(kind)}")
        if "target" in meta:
            line += f"; {int(meta['target'].sum())} TDEs"
        print(line)
        print("  median observations per band: "
              + ", ".join(f"{b} {meta[f'n_obs_{b}'].median():.0f}" for b in BANDS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
