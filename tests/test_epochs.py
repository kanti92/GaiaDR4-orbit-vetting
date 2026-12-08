#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import pytest

from gaiavet import make_synthetic_transits, epochs


@pytest.fixture(scope="module")
def transits():
    s = make_synthetic_transits(n_sources=120, mean_transits=25, seed=1)
    df = epochs.attach_source_columns(s["transits"], s["sources"],
                                      [c for c in s["sources"].columns if c.startswith("phot_")])
    df = epochs.add_magnitudes(df)
    return s, epochs.add_ccd_index(df)


def test_flux_to_magnitude_roundtrip():
    m = np.array([5.0, 12.5, 19.0])
    flux = 10 ** (-0.4 * (m - epochs.ZERO_POINTS["g"]))
    mag, err = epochs.flux_to_magnitude(flux, 0.01 * flux, "g")
    assert np.allclose(mag, m)
    assert np.allclose(err, 2.5 / np.log(10) * 0.01)
    with pytest.raises(ValueError):
        epochs.flux_to_magnitude(flux, band="z")


def test_attach_and_magnitudes_keep_rows(transits):
    s, df = transits
    assert len(df) == len(s["transits"])                     # every transit has nine rows
    assert {"mag_g", "mag_bp", "mag_rp", "bp_rp"} <= set(df.columns)
    assert df["mag_g"].between(2, 21).all()
    with pytest.raises(ValueError):
        epochs.attach_source_columns(s["transits"], s["sources"], ["no_such_column"])


def test_ccd_index_runs_one_to_nine(transits):
    _, df = transits
    per_transit = df.groupby(["source_id", "transit_id"])["ccd_column"].agg(["min", "max", "size"])
    assert (per_transit["min"] == 1).all() and (per_transit["max"] == 9).all() and (per_transit["size"] == 9).all()
    # a truncated transit is dropped
    cut = epochs.add_ccd_index(df.iloc[3:])
    assert len(cut) == len(df) - 9


def test_select_equality_and_range(transits):
    _, df = transits
    assert (epochs.select(df, "ccd_column", 1)["ccd_column"] == 1).all()
    sub = epochs.select(df, ["mag_g", "ccd_column"], [(3, 8), 1])
    assert sub["mag_g"].between(3, 8).all() and (sub["ccd_column"] == 1).all()
    with pytest.raises(ValueError):
        epochs.select(df, "nope", 1)


def test_flag_fractions_sum_to_one_and_sorted(transits):
    _, df = transits
    frac = epochs.flag_fractions(df, by="ccd_column")
    assert np.allclose(frac.sum(axis=0), 1)
    assert frac.loc[1024, 1] > 0 and (frac.loc[1024, 2:] == 0).all()     # first-CCD flag only on AF1
    maxima = frac.max(axis=1).to_numpy()
    assert (np.diff(maxima) <= 1e-12).all()
    assert len(epochs.flag_fractions(df, by="gate", top=2)) == 2


def test_retention_bounds_and_monotonic(transits):
    _, df = transits
    all_flags = df["ccd_flags"].unique()
    assert np.allclose(epochs.retention_per_source(df, all_flags)["rate"], 100)
    long, summary = epochs.retention_by_magnitude(df, {"base": [0], "ext": [0, 4096, 1024]})
    assert long["rate"].between(0, 100).all()
    piv = long.pivot_table(index=["bin", "source_id"], columns="whitelist", values="rate")
    assert (piv["ext"] >= piv["base"] - 1e-9).all()                    # a superset never keeps less
    bright = summary[(summary["bin"] == "3-5")].set_index("whitelist")["mean_rate"]
    assert bright["ext"] > bright["base"] + 10                          # gated flags matter for bright stars
    assert set(summary.columns) == {"whitelist", "bin", "mean_rate", "std_rate", "mean_accepted", "n_sources"}


def test_duplicate_transits_recovers_injected(transits):
    s, df = transits
    per_source, dups = epochs.duplicate_transits(df)
    found = int(per_source["n_duplicates"].sum())
    assert s["n_duplicates"] <= found <= s["n_duplicates"] + 3         # all injected, at most a few chance pairs
    assert len(dups) == found and (dups["delta_t_s"] <= 100).all()
    none, _ = epochs.duplicate_transits(df, threshold_s=0)
    assert none["n_duplicates"].sum() == 0
    table, fractions = epochs.duplicates_by_magnitude(df)
    assert len(table) == len(epochs.magnitude_bins()) == len(fractions)
    assert table["sources_with_duplicates"].dropna().between(0, 100).all()


def test_magnitude_bins():
    bins = epochs.magnitude_bins(2, 22, 2, 1)
    assert bins[0] == (2, 4) and bins[-1] == (20, 22) and len(bins) == 19
