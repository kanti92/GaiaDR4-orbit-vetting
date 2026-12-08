#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Feature engineering for the vetting of astrometric orbital solutions.

    The guiding rule, learnt the hard way, is "mechanism, not selection". Features that measure how
    trustworthy a fit is (significance, goodness of fit, scan-angle harmonics, how well constrained
    the period is) are in. Features that encode the selection function of the confirmation surveys
    (parallax, brightness, proximity) or the physical regime itself (raw period, eccentricity, mass
    function) are out, because a classifier learns them first and learns the wrong thing.
"""

import re
import numpy as np
import pandas as pd

# Image-domain features of the all-source astrometry table (independent of the orbital fit)
IMAGE_FEATURES = ["ipd_gof_harmonic_amplitude", "ipd_frac_high_gof", "sea_power_ratio",
                  "sea_power_fraction", "sea_max_gap", "sea_num_transits", "sea_num_components"]

# The production feature set of the PU scorer (regime agnostic, no proximity confounder)
DEFAULT_FEATURES = ["kep.0.dnuH3Best", "DBIC_K1H[!0]", "chi2r_jit", "snr_P", "perio.0.log10fap", "kep.0.snr_as"]

# Known confounders, kept out of every model on purpose
CONFOUNDERS = ["lin.snr_plx", "lin.plx", "kep.0.P", "kep.0.e", "kep.0.fmass", "cos_i"]


def _ratio(num, den):
    den = pd.to_numeric(den, errors="coerce")
    num = pd.to_numeric(num, errors="coerce")
    return np.where(den.isna() | (den == 0), np.nan, num / den)


def add_derived_features(df):
    """Add the derived signal-to-noise ratios and residual ratios used by the models.

    snr_P, snr_e, snr_i : parameter over its error, regime agnostic measures of how well constrained
                          the orbit is (a real orbit has a well determined period, an alias does not)
    nmaxres             : largest residual in units of the median absolute deviation
    snr_amp3th          : third-harmonic amplitude over its error (scan-angle signature)
    cos_i               : cosine of the inclination, for validation plots only
    """
    out = df.copy()
    for par in ("P", "e", "i"):
        if f"kep.0.{par}" in out.columns and f"kep.0.{par}_err" in out.columns:
            out[f"snr_{par}"] = _ratio(out[f"kep.0.{par}"], out[f"kep.0.{par}_err"])
    if {"maxres", "mad"} <= set(out.columns):
        out["nmaxres"] = _ratio(out["maxres"], out["mad"])
    if {"amp3th", "amp3th_err"} <= set(out.columns):
        out["snr_amp3th"] = _ratio(out["amp3th"], out["amp3th_err"])
    if "kep.0.i" in out.columns:
        out["cos_i"] = np.cos(pd.to_numeric(out["kep.0.i"], errors="coerce"))
    return out


def join_by_source_id(df, other, cols):
    """Map columns of ``other`` (one row per source_id) onto ``df`` by source_id."""
    a = other.copy()
    a["source_id"] = a["source_id"].astype(str)
    a = a.drop_duplicates("source_id").set_index("source_id")
    sid = df["source_id"].astype(str)
    out = df.copy()
    for c in cols:
        out[c] = sid.map(a[c]).to_numpy()
    return out


def physical_cut(df, col="kep.0.fmass", lo=0.0, hi=1.0):
    """Keep the rows with lo < col <= hi (default, a physical mass function)."""
    v = pd.to_numeric(df[col], errors="coerce")
    return df[(v > lo) & (v <= hi)].reset_index(drop=True)


def clean_table(df, keep=(), max_nan_frac=0.5, max_abs=1e15):
    """Replace inf by NaN, drop the columns and rows that are mostly NaN and the rows with garbage values.

    Columns listed in ``keep`` are never dropped, so sparse but wanted features survive.
    """
    out = df.replace([np.inf, -np.inf], np.nan)
    keep = set(keep) | {"source_id"}
    col_nan = out.isna().mean()
    out = out.drop(columns=[c for c in col_nan[col_nan > max_nan_frac].index if c not in keep])
    out = out.loc[out.isna().mean(axis=1) <= max_nan_frac]
    num = [c for c in out.select_dtypes(include="number").columns if c != "source_id"]
    out = out.loc[~(out[num].abs() > max_abs).any(axis=1)]
    return out.reset_index(drop=True)


def safe_name(col):
    """Column name accepted by every learner (letters, digits and underscores only)."""
    return re.sub(r"[^0-9A-Za-z_]", "_", col)


def feature_matrix(df, features=DEFAULT_FEATURES):
    """Numeric feature frame with safe column names, inf turned into NaN (the learners impute)."""
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns: {missing}")
    X = df[list(features)].apply(pd.to_numeric, errors="coerce").astype("float64")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.rename(columns={c: safe_name(c) for c in features})
