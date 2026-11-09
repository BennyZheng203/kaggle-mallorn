"""
Light-curve features

Can be separated into the following groups:
- Avocado features as found in Boone et al 2019 (Winners of PLAsTiCC), (33)
- feets transient fits (SN model fitting and linear exponential model) gives 13 features per band (78)
- Variability statistics, reduced χ² test for flux and variability ampltitude in flux. 2 per band (12)
- Data quality i.e. nubmer of observations, baseline days, where the peaks lie within the time frame etc (10)
- Variability, number of flares, excess variance, structure functions (5)
- Shape features, rise time and fall times for 20%, 50%. Exponential timescales, power law time scales and fits etc (14)
- Colour and temperature (21)
- Brightness and redshift (12)
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import feets
import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from joblib import Parallel, delayed
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from mallorn.data import BANDS, PROCESSED_DIR, objects, observations


class LightCurveModel:
    # GP of one object, evaluated on a 1-day grid in every band.

    def __init__(self, lc, z):
        self.z = max(z, 0.0)
        flux, err = lc["flux"].to_numpy(), lc["flux_err"].to_numpy()
        good = lc["snr"].to_numpy() > 3
        self.scale = np.percentile(np.abs(flux[good] if good.any() else flux), 95) or 1.0
        X = np.column_stack([lc["mjd"], lc["wavelength"]])
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=[20.0, 6000.0], length_scale_bounds=[(1.0, 1000.0), (6000.0, 6000.0)], nu=1.5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # the fixed wavelength scale "sits on its bound"
            self.gp = GaussianProcessRegressor(kernel, alpha=(err / self.scale) ** 2).fit(X, flux / self.scale)

        self.mjd = np.arange(lc["mjd"].min(), lc["mjd"].max() + 1.0, 1.0)
        self.mean, self.std = {}, {}
        for band, wavelength in BANDS.items():
            mean, std = self.gp.predict(np.column_stack([self.mjd, np.full(len(self.mjd), wavelength)]), return_std=True)
            self.mean[band], self.std[band] = mean * self.scale, std * self.scale

        # Peak: the brightest moment of g + r + i together.
        self.gri = self.mean["g"] + self.mean["r"] + self.mean["i"]
        self.i_peak = int(np.argmax(self.gri))
        self.t_peak = self.mjd[self.i_peak]
        # Days since peak in the object's rest frame: time runs (1 + z) times slower for us.
        self.phase = (self.mjd - self.t_peak) / (1 + self.z)

    def at_phase(self, band, phase):
        # GP mean and std at a rest-frame phase (NaN outside the observed span).
        if not self.phase[0] <= phase <= self.phase[-1]:
            return np.nan, np.nan
        i = int(np.argmin(np.abs(self.phase - phase)))
        return self.mean[band][i], self.std[band][i]

    def time_scale(self):
        return self.gp.kernel_.k2.length_scale[0]


def brightness_features(model, z, distmod):
    features = {"Z": z, "gp_time_scale": model.time_scale(), "gp_amplitude": model.scale}
    for band in BANDS:
        features[f"peak_flux_{band}"] = model.mean[band][model.i_peak]
    features["peak_snr_r"] = model.mean["r"][model.i_peak] / model.std["r"][model.i_peak]
    for band in ["g", "r"]:
        flux = features[f"peak_flux_{band}"]
        apparent = 23.9 - 2.5 * np.log10(flux) if flux > 0 else np.nan
        features[f"peak_absmag_{band}"] = apparent - distmod + 2.5 * np.log10(1 + max(z, 0.0))
    return features


COLOUR_PAIRS = [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z")]
COLOUR_PHASES = [0, 30, 60, 100]
HC_OVER_K = 1.4388e8  # Angstrom * K
TRIAL_T = np.logspace(3.5, 5.0, 150)  # 3,000 K to 100,000 K


def colour(model, blue, red, phase):
    f_blue, s_blue = model.at_phase(blue, phase)
    f_red, s_red = model.at_phase(red, phase)
    if f_blue > 2 * s_blue and f_red > 2 * s_red:
        return -2.5 * np.log10(f_blue / f_red)
    return np.nan


def blackbody_shape(wavelength, temperature):
    # B_nu up to a constant: nu^3 / (exp(h nu / k T) - 1), with nu ∝ 1 / wavelength.
    return wavelength ** -3.0 / np.expm1(HC_OVER_K / (wavelength * temperature))


def blackbody_temperature(model, phase):
    flux, err = np.array([model.at_phase(band, phase) for band in BANDS]).T
    detected = flux > 2 * err
    if detected.sum() < 3:
        return np.nan
    rest_wavelength = np.array(list(BANDS.values()))[detected] / (1 + model.z)
    flux, weight = flux[detected], err[detected] ** -2.0
    chi2 = []
    for temperature in TRIAL_T:
        shape = blackbody_shape(rest_wavelength, temperature)
        amplitude = np.sum(weight * flux * shape) / np.sum(weight * shape ** 2)
        chi2.append(np.sum(weight * (flux - amplitude * shape) ** 2))
    return TRIAL_T[int(np.argmin(chi2))]


def colour_features(model):
    features = {}
    for blue, red in COLOUR_PAIRS:
        for phase in COLOUR_PHASES:
            features[f"{blue}-{red}_{phase:+d}d"] = colour(model, blue, red, phase)
    # How fast g - r reddens over the first 100 rest-frame days (mag per day).
    phases = np.arange(0, 101, 5)
    g_r = np.array([colour(model, "g", "r", p) for p in phases])
    ok = np.isfinite(g_r)
    features["g-r_slope"] = np.polyfit(phases[ok], g_r[ok], 1)[0] if ok.sum() >= 3 else np.nan
    for phase in [0, 30, 60]:
        features[f"temperature_{phase:+d}d"] = blackbody_temperature(model, phase)
    features["log_temperature_change_0_60d"] = np.log10(features["temperature_+60d"] / features["temperature_+0d"])
    return features


def crossing_time(model, band, fraction, direction):
    # Rest-frame days from peak until the GP flux first drops below `fraction` of peak.
    flux = model.mean[band]
    peak = flux[model.i_peak]
    indices = range(model.i_peak, -1, -1) if direction == "before" else range(model.i_peak, len(flux))
    for i in indices:
        if flux[i] < fraction * peak:
            return abs(model.phase[i])
    return np.nan


def flare_window(model, band, direction, floor, max_days):
    # Grid indices from the peak outwards, for as long as the flux stays above `floor` x peak.
    flux, phase = model.mean[band], model.phase
    peak = flux[model.i_peak]
    step = -1 if direction == "before" else 1
    i = model.i_peak
    while 0 <= i + step < len(flux) and flux[i + step] > floor * peak and abs(phase[i + step]) <= max_days:
        i += step
    return slice(min(i, model.i_peak), max(i, model.i_peak) + 1)


def fit_or_nan(function, x, y, sigma, p0, bounds):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)  # we only use the best-fit values, not their covariance
            params, _ = curve_fit(function, x, y, p0=p0, sigma=sigma, bounds=bounds, maxfev=5000)
    except (RuntimeError, ValueError):
        return None, np.nan
    chi2 = np.sum(((y - function(x, *params)) / sigma) ** 2)
    return params, chi2


def rise_model(t, amplitude, t_start, n):
    return amplitude * np.clip(t - t_start, 1e-3, None) ** n


def powerlaw_decline(t, amplitude, p, t_disruption):
    return amplitude * (np.clip(t - t_disruption, 1e-3, None) / 100.0) ** -p


def exponential_decline(t, amplitude, tau):
    return amplitude * np.exp(-t / tau)


def bazin(t, amplitude, t0, tau_rise, tau_fall, baseline):
    return amplitude * np.exp(-(t - t0) / tau_fall) / (1 + np.exp(-(t - t0) / tau_rise)) + baseline


def shape_features(model, lc, band="r"):
    features = {}
    for fraction in [0.2, 0.5]:
        features[f"rise_time_{int(fraction * 100)}"] = crossing_time(model, band, fraction, "before")
        features[f"decline_time_{int(fraction * 100)}"] = crossing_time(model, band, fraction, "after")
    features["fwhm"] = features["rise_time_50"] + features["decline_time_50"]

    flux, err, phase = model.mean[band], model.std[band], model.phase
    peak = flux[model.i_peak]

    # Rise: the stretch before peak where the flux stays above 10% of peak (at most 300 days).
    window = flare_window(model, band, "before", 0.1, 300)
    t = phase[window]
    if len(t) >= 10:
        params, _ = fit_or_nan(rise_model, t, flux[window], err[window],
                               p0=[peak / (5 - t[0]) ** 2, t[0] - 5, 2.0],
                               bounds=([0, t[0] - 300, 0.3], [np.inf, t[0] - 0.5, 6]))
        features["rise_index"] = params[2] if params is not None else np.nan
        # Start of the flare: where the rise fit reaches zero flux (the disruption time for a TDE).
        t_start = params[1] if params is not None else t[0]
    else:
        features["rise_index"] = np.nan
        t_start = phase[window][0] if len(phase[window]) else -30.0
    features["flare_start"] = t_start

    # Decline: the stretch after peak where the flux stays above 5% of peak (at most 200 days).
    window = flare_window(model, band, "after", 0.05, 200)
    if len(phase[window]) >= 10:
        decline = lambda t, amplitude, p: powerlaw_decline(t, amplitude, p, t_start)
        params, chi2_pl = fit_or_nan(decline, phase[window], flux[window], err[window],
                                     p0=[peak, 5 / 3], bounds=([0, 0.1], [np.inf, 10]))
        features["decline_powerlaw_index"] = params[1] if params is not None else np.nan
        params, chi2_exp = fit_or_nan(exponential_decline, phase[window], flux[window], err[window],
                                      p0=[peak, 50.0], bounds=([0, 1], [np.inf, 2000]))
        features["decline_exp_tau"] = params[1] if params is not None else np.nan
        features["delta_chi2_exp_minus_powerlaw"] = (chi2_exp - chi2_pl) / len(phase[window])
    else:
        features.update(decline_powerlaw_index=np.nan, decline_exp_tau=np.nan, delta_chi2_exp_minus_powerlaw=np.nan)

    # Late decline in magnitudes per rest-frame day, +60 to +150 days.
    window = (phase >= 60) & (phase <= 150) & (flux > 2 * err)
    # Magnitudes grow as the source fades, so a positive slope is a decline.
    features["late_decline_mag_per_day"] = (
        np.polyfit(phase[window], -2.5 * np.log10(flux[window]), 1)[0] if window.sum() >= 10 else np.nan)

    # Bazin fit to the raw data around the peak.
    rows = lc[lc["band"] == band]
    t = (rows["mjd"].to_numpy() - model.t_peak) / (1 + model.z)
    near = (t > -150) & (t < 400)
    params, chi2 = fit_or_nan(bazin, t[near], rows["flux"].to_numpy()[near], rows["flux_err"].to_numpy()[near],
                              p0=[2 * max(peak, 1e-3), 0.0, 10.0, 40.0, 0.0],
                              bounds=([0, -100, 0.5, 1, -np.inf], [np.inf, 100, 200, 1000, np.inf]))
    features["bazin_tau_rise"] = params[2] if params is not None else np.nan
    features["bazin_tau_fall"] = params[3] if params is not None else np.nan
    features["bazin_reduced_chi2"] = chi2 / max(near.sum() - 5, 1) if params is not None else np.nan
    return features


FLARE_WINDOW = (-50, 300)  # rest-frame days around the main peak


def structure_function(t, flux, err, lag_min, lag_max):
    i, j = np.triu_indices(len(t), k=1)
    lag = np.abs(t[j] - t[i])
    use = (lag >= lag_min) & (lag < lag_max)
    if use.sum() < 10:
        return np.nan
    variance = np.mean((flux[j] - flux[i])[use] ** 2) - np.mean((err[i] ** 2 + err[j] ** 2)[use])
    return np.sqrt(max(variance, 0.0))


def variability_features(model, lc):
    features = {}
    noise = np.sqrt(model.std["g"] ** 2 + model.std["r"] ** 2 + model.std["i"] ** 2)
    main = model.gri[model.i_peak]
    peaks, _ = find_peaks(model.gri, prominence=3 * np.median(noise), height=0.3 * main)
    features["n_flares"] = max(len(peaks), 1)

    peak_flux = max(abs(model.mean["r"][model.i_peak]), 1e-3)
    phase = (lc["mjd"].to_numpy() - model.t_peak) / (1 + model.z)
    off = (phase < FLARE_WINDOW[0]) | (phase > FLARE_WINDOW[1])
    chi2, dof, excess = 0.0, 0, []
    for band in BANDS:
        rows = lc[off & (lc["band"] == band).to_numpy()]
        if len(rows) < 3:
            continue
        flux, err = rows["flux"].to_numpy(), rows["flux_err"].to_numpy()
        weight = err ** -2.0
        mean = np.sum(weight * flux) / np.sum(weight)
        chi2 += np.sum(((flux - mean) / err) ** 2)
        dof += len(rows) - 1
        excess.append((np.var(flux) - np.mean(err ** 2)) / peak_flux ** 2)
    features["offpeak_reduced_chi2"] = chi2 / dof if dof else np.nan
    features["offpeak_excess_variance"] = np.median(excess) if excess else np.nan

    sf_short, sf_long = [], []
    for band in ["r", "i"]:
        rows = lc[lc["band"] == band]
        t = rows["mjd"].to_numpy() / (1 + model.z)
        flux, err = rows["flux"].to_numpy(), rows["flux_err"].to_numpy()
        sf_short.append(structure_function(t, flux, err, 1, 30))
        sf_long.append(structure_function(t, flux, err, 100, 1000))
    features["sf_short"] = np.nanmean(sf_short) / peak_flux
    features["sf_long"] = np.nanmean(sf_long) / peak_flux
    return features


def variability_indices(lc):
    # The radio-transient variability indices, per band over the whole light curve:
    # eta = reduced chi2 of the fluxes about their inverse-variance weighted mean,
    # V = sample standard deviation / mean flux (the fractional amplitude of variability).
    features = {}
    for band in BANDS:
        rows = lc[(lc["band"] == band).to_numpy()]
        flux, err = rows["flux"].to_numpy(), rows["flux_err"].to_numpy()
        if len(flux) < 2:
            features[f"eta_{band}"] = features[f"V_{band}"] = np.nan
            continue
        weight = err ** -2.0
        weighted_mean = np.sum(weight * flux) / np.sum(weight)
        features[f"eta_{band}"] = np.sum(((flux - weighted_mean) / err) ** 2) / (len(flux) - 1)
        # Difference-imaging fluxes can average to zero or below in faint bands, where a fractional amplitude means nothing.
        mean = flux.mean()
        features[f"V_{band}"] = flux.std(ddof=1) / mean if mean > 0 else np.nan
    return features


def quality_features(model, lc):
    features = {"n_obs": len(lc), "baseline_days": lc["mjd"].max() - lc["mjd"].min()}
    for band in BANDS:
        features[f"n_snr3_{band}"] = int(((lc["band"] == band) & (lc["snr"] > 3)).sum())
    phase = (lc["mjd"].to_numpy() - model.t_peak) / (1 + model.z)
    in_flare = (phase > -50) & (phase < 150)
    features["n_flare_points_snr3"] = int((in_flare & (lc["snr"].to_numpy() > 3)).sum())
    features["peak_in_first_or_last_30d"] = int(min(model.t_peak - model.mjd[0], model.mjd[-1] - model.t_peak) < 30)
    return features


def normalised_difference(flux_1, flux_2):
    total = abs(flux_1) + abs(flux_2)
    return (flux_2 - flux_1) / total if total > 0 else np.nan


def avocado_features(model, lc, z_err):
    features = {"Z_err": z_err}
    i_flux = model.mean["i"]
    max_i, min_i = i_flux.max(), i_flux.min()
    features["max_mag"] = 23.9 - 2.5 * np.log10(max_i) if max_i > 0 else np.nan
    features["pos_flux_ratio"] = max_i / (max_i - min_i) if max_i > min_i else np.nan

    i_min = int(np.argmin(model.gri))
    for when, index in [("max", model.i_peak), ("min", i_min)]:
        for colour, (band_1, band_2) in [("blue", ("g", "i")), ("red", ("i", "y"))]:
            features[f"{when}_flux_ratio_{colour}"] = normalised_difference(model.mean[band_1][index], model.mean[band_2][index])
    features["max_dt"] = model.mjd[np.argmax(model.mean["y"])] - model.mjd[np.argmax(model.mean["g"])]

    positive, negative = np.clip(i_flux, 0, None), np.clip(-i_flux, 0, None)
    features["positive_width"] = positive.sum() / positive.max() if positive.max() > 0 else np.nan  # 1-day grid
    features["negative_width"] = negative.sum() / negative.max() if negative.max() > 0 else 0.0

    for fraction in [0.2, 0.5]:
        for direction, label in [("after", "fwd"), ("before", "bwd")]:
            t_g, t_i, t_y = (crossing_time(model, band, fraction, direction) for band in "giy")
            features[f"time_{label}_max_{fraction}_ratio_blue"] = t_g / t_i if t_i > 0 else np.nan
            features[f"time_{label}_max_{fraction}_ratio_red"] = t_y / t_i if t_i > 0 else np.nan

    snr = lc["snr"].to_numpy()
    features["frac_s2n_5"] = np.mean(snr > 5)
    features["frac_s2n_-5"] = np.mean(snr < -5)
    features["frac_background"] = np.mean(np.abs(snr) < 3)
    bright = lc["mjd"].to_numpy()[snr > 5]
    features["time_width_s2n_5"] = bright.max() - bright.min() if len(bright) else 0.0

    dt = lc["mjd"].to_numpy() - model.t_peak
    features["count_max_center"] = int(np.sum(np.abs(dt) < 5))
    for days in [20, 50, 100]:
        features[f"count_max_rise_{days}"] = int(np.sum((dt > -days) & (dt < 5)))
        features[f"count_max_fall_{days}"] = int(np.sum((dt > -5) & (dt < days)))

    ratios = []
    for band in BANDS:
        heights = np.sort(model.mean[band][find_peaks(model.mean[band])[0]])[::-1]
        if len(heights) and heights[0] > 0:
            ratios.append(heights[1] / heights[0] if len(heights) > 1 else 0.0)
    features["peak_frac_2"] = np.mean(ratios) if ratios else np.nan
    features["total_s2n"] = np.sqrt(np.sum(snr ** 2))

    differences = {p: [] for p in [10, 30, 70, 90]}
    for band in BANDS:
        flux = lc.loc[lc["band"] == band, "flux"].to_numpy()
        gp_range = model.mean[band].max() - model.mean[band].min()
        if len(flux) < 3 or gp_range <= 0:
            continue
        levels = dict(zip([10, 30, 50, 70, 90], np.percentile(flux, [10, 30, 50, 70, 90])))
        for p in differences:
            differences[p].append((levels[p] - levels[50]) / gp_range)
    for p, values in differences.items():
        features[f"percentile_diff_{p}_50"] = np.median(values) if values else np.nan
    return features


# feets' default MCMC (128 steps) often stops short of the best fit; 1024 steps brings the
# Villar fits' median reduced chi2 from about 9 to about 1, for ~0.1 s per object.
FEETS_MODELS = [feets.extractors.VillarFit(mcmc_niter=1024), feets.extractors.LinexpFit(mcmc_niter=1024)]
FIT_WINDOW = (-150, 400)  # rest-frame days around the GP peak, as for the Bazin fit


def feets_features(model, lc):
    features = {}
    phase = (lc["mjd"].to_numpy() - model.t_peak) / (1 + model.z)
    near = (phase > FIT_WINDOW[0]) & (phase < FIT_WINDOW[1])
    for band in BANDS:
        rows = near & (lc["band"] == band).to_numpy()
        data = dict(time=phase[rows], flux=lc["flux"].to_numpy()[rows], flux_error=lc["flux_err"].to_numpy()[rows])
        for extractor in FEETS_MODELS:
            try:
                values = extractor.extract(**data)
            except Exception:  # too few points for the fit
                values = {name: np.nan for name in extractor.get_features()}
            # feets names its features in a frozenset, whose order changes with Python's hash seed: sort them,
            # so the columns come out in the same order in every run.
            for name in sorted(values):
                features[f"feets_{band}_{name}"] = float(np.ravel(values[name])[0])
    return features


FEATURE_GROUPS = [
    ("brightness", lambda m, lc, row: brightness_features(m, row["Z"], row["distmod"])),
    ("colour", lambda m, lc, row: colour_features(m)),
    ("shape", lambda m, lc, row: shape_features(m, lc)),
    ("variability", lambda m, lc, row: variability_features(m, lc)),
    ("variability indices", lambda m, lc, row: variability_indices(lc)),
    ("quality", lambda m, lc, row: quality_features(m, lc)),
    ("avocado", lambda m, lc, row: avocado_features(m, lc, row["Z_err"])),
    ("feets", lambda m, lc, row: feets_features(m, lc)),
]


def extract_features(object_id, lc, row):
    features = {"object_id": object_id}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # log10 of NaN, empty slices, ...
        try:
            model = LightCurveModel(lc, row["Z"])
        except Exception as error:
            features["error"] = f"gp: {error}"
            return features
        for name, group in FEATURE_GROUPS:
            try:
                features.update(group(model, lc, row))
            except Exception as error:
                features["error"] = f"{name}: {error}"
    return features


def build_features(lcs, meta, n_jobs=-1):
    """Features of every object in `meta`, with `SpecType` and `target` joined on where present.

    `lcs` maps object_id to its observations (see `lightcurves`). The distance
    modulus is recomputed from `meta["Z"]`, so a changed `Z` changes every
    redshift-dependent feature.
    """
    meta = meta.assign(distmod=distance_modulus(meta["Z"]))
    rows = Parallel(n_jobs=n_jobs, batch_size=16)(
        delayed(extract_features)(object_id, lcs[object_id], meta.loc[object_id]) for object_id in meta.index)
    features = pd.DataFrame(rows).set_index("object_id")
    labels = [c for c in ["SpecType", "target"] if c in meta]
    return features.join(meta[labels])


def lightcurves(obs):
    """One observation table per object, keyed by object_id."""
    return dict(tuple(obs.groupby("object_id", sort=False)))


def distance_modulus(z):
    # Planck 2018 cosmology. Photometric redshifts can be <= 0, so clip them.
    return Planck18.distmod(np.clip(np.asarray(z, dtype=float), 1e-3, None)).value


LABEL_COLUMNS = ["SpecType", "target", "error"]


def redundant_columns(features: pd.DataFrame, threshold: float = 0.995) -> tuple[list[str], pd.DataFrame]:
    """Constant features, and features that duplicate an earlier one (notebook 02, section 10).

    A pair is a duplicate when |Spearman rho| > `threshold` on the given objects
    and the two are missing on the same objects (to within 1%); the feature that
    comes first is kept. Returns the constant columns and a table of the
    duplicates (`dropped`, `duplicate of`, `spearman ρ`).
    """
    columns = [c for c in features.columns if c not in LABEL_COLUMNS]
    values = features[columns].replace([np.inf, -np.inf], np.nan)
    constant = [c for c in columns if values[c].nunique(dropna=True) <= 1]
    candidates = [c for c in columns if c not in constant]

    # Quick screen: correlation of ranks, with missing values set to the middle rank.
    ranks = values[candidates].rank(pct=True)
    screen = np.abs(np.corrcoef(ranks.fillna(0.5).to_numpy().T)) > threshold
    is_missing = ranks.isna().to_numpy()

    duplicates, kept = [], []
    for j, column in enumerate(candidates):
        for i in kept:
            if not screen[i, j] or np.mean(is_missing[:, i] != is_missing[:, j]) > 0.01:
                continue
            rho = values[candidates[i]].corr(values[column], method="spearman")
            if abs(rho) > threshold:
                duplicates.append({"dropped": column, "duplicate of": candidates[i], "spearman ρ": round(rho, 4)})
                break
        else:
            kept.append(j)
    return constant, pd.DataFrame(duplicates, columns=["dropped", "duplicate of", "spearman ρ"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build features_train.parquet and features_test.parquet.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args(argv)
    tables = {}
    for kind in ("train", "test"):
        start = time.perf_counter()
        obs = observations(kind)
        tables[kind] = build_features(lightcurves(obs), objects(kind, obs))
        failed = tables[kind]["error"].notna().sum() if "error" in tables[kind] else 0
        print(f"{kind}: {tables[kind].shape} in {(time.perf_counter() - start) / 60:.1f} min, "
              f"{failed} objects with a failed group", flush=True)
    constant, duplicates = redundant_columns(tables["train"])
    dropped = constant + duplicates["dropped"].tolist()
    print(f"dropping {len(constant)} constant and {len(duplicates)} duplicate features")
    for kind, table in tables.items():
        path = args.processed_dir / f"features_{kind}.parquet"
        table.drop(columns=dropped, errors="ignore").to_parquet(path)
        print(f"{kind} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
