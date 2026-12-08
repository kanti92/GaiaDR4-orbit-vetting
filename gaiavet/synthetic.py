#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Synthetic solution tables with the column layout expected by the rest of the package, so that
    the notebooks and the tests run end to end without any Gaia product. Two populations are drawn,
    "real" orbits (significant periodogram, high astrometric S/N, small third-harmonic frequency
    shift) and "spurious" fits (the opposite), plus anchor catalogues built from them. The numbers
    are not meant to reproduce Gaia, only the structure of the problem.
"""

import numpy as np
import pandas as pd


def make_synthetic_sample(n_sources=5000, frac_real=0.3, n_orbit_anchors=120, n_drift_anchors=40,
                          n_flat_anchors=10, seed=0):
    """Build a toy candidate table and its anchor catalogues.

    Parameters
    ----------
    n_sources : int
        Rows of the candidate table.
    frac_real : float
        Fraction of rows drawn from the "real orbit" population.
    n_orbit_anchors, n_drift_anchors, n_flat_anchors : int
        Sizes of the three anchor catalogues (orbit = positives, drift and flat = negatives).
    seed : int
        Seed of the random generator.

    Returns
    -------
    dict with keys 'table' (candidate DataFrame), 'orbit', 'drift', 'flat' (anchor DataFrames) and
    'truth' (boolean Series, True for the rows drawn from the real population).
    """
    rng = np.random.default_rng(seed)
    n_real = int(n_sources * frac_real)
    real = np.r_[np.ones(n_real, bool), np.zeros(n_sources - n_real, bool)]
    rng.shuffle(real)

    P = 10 ** rng.uniform(0.5, 3.3, n_sources)                       # period [d]
    P_err = P * 10 ** rng.uniform(-3.5, -0.3, n_sources)
    P_err[real] *= 0.1
    e = np.clip(rng.beta(1.2, 4, n_sources), 0, 0.98)
    e[~real] = np.clip(e[~real] + rng.uniform(0, 0.6, (~real).sum()), 0, 0.99)
    i = rng.uniform(0.05, np.pi - 0.05, n_sources)
    snr_as = 10 ** np.where(real, rng.normal(1.3, 0.35, n_sources), rng.normal(0.75, 0.4, n_sources))
    log10fap = np.where(real, rng.normal(-8, 3, n_sources), rng.normal(-2.5, 1.5, n_sources))
    log10fap = np.minimum(log10fap, 0)
    dnu = 10 ** np.where(real, rng.normal(-3.8, 0.4, n_sources), rng.normal(-2.7, 0.5, n_sources))
    chi2r = np.where(real, rng.normal(1.05, 0.15, n_sources), rng.normal(1.4, 0.5, n_sources))
    dbic_k0 = np.where(real, rng.gamma(4, 40, n_sources), rng.gamma(2, 25, n_sources))
    dbic_k1h = np.where(real, rng.normal(-5, 8, n_sources), rng.normal(8, 10, n_sources))
    fmass = 10 ** np.where(real, rng.uniform(-6, -1, n_sources), rng.uniform(-7, 0.3, n_sources))
    as_mas = snr_as * 10 ** rng.uniform(-2, -1.2, n_sources)
    plx = 10 ** rng.uniform(0, 2, n_sources)
    mad = 10 ** rng.uniform(-1.5, -0.5, n_sources)
    amp3th = np.abs(rng.normal(0, 0.05, n_sources)) * np.where(real, 1, 3)
    amp3th_err = 10 ** rng.uniform(-2.5, -1.5, n_sources)

    table = pd.DataFrame({
        "source_id": np.arange(10**17, 10**17 + n_sources, dtype="int64"),
        "kep.0.P": P, "kep.0.P_err": P_err,
        "kep.0.e": e, "kep.0.e_err": np.abs(rng.normal(0.05, 0.03, n_sources)) + 1e-3,
        "kep.0.i": i, "kep.0.i_err": np.abs(rng.normal(0.1, 0.05, n_sources)) + 1e-3,
        "kep.0.fmass": fmass, "kep.0.snr_as": snr_as, "kep.0.as": as_mas,
        "kep.0.dnuH3Best": dnu, "DBIC_K0": dbic_k0, "DBIC_K1H[!0]": dbic_k1h,
        "perio.0.log10fap": log10fap, "chi2r_jit": chi2r, "F2": rng.normal(0, 1.5, n_sources),
        "maxres": mad * rng.uniform(2, 6, n_sources), "mad": mad,
        "amp3th": amp3th, "amp3th_err": amp3th_err,
        "lin.plx": plx, "lin.snr_plx": plx / 10 ** rng.uniform(-1.5, -0.5, n_sources),
        "ipd_gof_harmonic_amplitude": np.abs(rng.normal(0.02, 0.02, n_sources)) * np.where(real, 1, 2),
        "sea_power_ratio": np.abs(rng.normal(0.1, 0.1, n_sources)) * np.where(real, 1, 2.5),
    })
    # A few NaN and garbage values, as in a real table
    table.loc[rng.choice(n_sources, n_sources // 50, replace=False), "chi2r_jit"] = np.nan
    table.loc[rng.choice(n_sources, 3, replace=False), "kep.0.fmass"] = 1e16

    # Anchor catalogues. Orbit anchors are real rows whose catalogue period matches the fit (most of
    # them) or does not (a few, the short-period aliases of long-period companions).
    real_idx = np.where(real)[0]
    spur_idx = np.where(~real)[0]
    orb = rng.choice(real_idx, n_orbit_anchors, replace=False)
    mismatch = rng.random(n_orbit_anchors) < 0.15
    pl_orbper = table.loc[orb, "kep.0.P"].to_numpy() * np.where(mismatch, 10 ** rng.uniform(0.5, 1.5, n_orbit_anchors),
                                                                 rng.normal(1, 0.03, n_orbit_anchors))
    orbit = pd.DataFrame({"source_id": table.loc[orb, "source_id"].to_numpy(),
                          "pl_orbper": pl_orbper,
                          "pl_assini_mas": table.loc[orb, "kep.0.as"].to_numpy() * rng.uniform(0.3, 0.9, n_orbit_anchors),
                          "in_footprint": True, "in_singlestar": False})
    dr = rng.choice(spur_idx, n_drift_anchors, replace=False)
    drift = pd.DataFrame({"source_id": table.loc[dr, "source_id"].to_numpy(), "in_footprint": True,
                          "in_singlestar": False})
    fl = rng.choice(np.setdiff1d(spur_idx, dr), n_flat_anchors, replace=False)
    flat = pd.DataFrame({"source_id": table.loc[fl, "source_id"].to_numpy(), "in_footprint": True,
                         "in_singlestar": False})
    # one anchor outside the footprint and one single-star fit, to exercise the anchor filter
    orbit.loc[0, "in_footprint"] = False
    drift.loc[0, "in_singlestar"] = True

    return {"table": table, "orbit": orbit, "drift": drift, "flat": flat,
            "truth": pd.Series(real, index=table.index, name="is_real")}
