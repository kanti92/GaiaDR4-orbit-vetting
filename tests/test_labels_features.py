#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import pytest

from gaiavet import features, labels


def test_filter_anchors_drops_outside_footprint_and_single_stars(sample):
    orbit = labels.filter_anchors(sample["orbit"])
    drift = labels.filter_anchors(sample["drift"])
    assert len(orbit) == len(sample["orbit"]) - 1
    assert len(drift) == len(sample["drift"]) - 1
    assert orbit["in_footprint"].all() and not drift["in_singlestar"].any()


def test_genuine_orbit_excludes_period_mismatches(sample):
    orbit = labels.filter_anchors(sample["orbit"])
    ids = labels.genuine_orbit_ids(sample["table"], orbit)
    ratio = sample["table"].set_index(sample["table"]["source_id"].astype(str)).loc[
        orbit["source_id"].astype(str), "kep.0.P"].to_numpy() / orbit["pl_orbper"].to_numpy()
    matched = set(orbit.loc[np.abs(ratio - 1) < 0.15, "source_id"].astype(str))
    assert ids <= matched                      # never a mismatched period
    assert len(ids) > 0.5 * len(orbit)         # most anchors are recovered
    # a tighter tolerance can only remove positives
    assert labels.genuine_orbit_ids(sample["table"], orbit, tol=0.02) <= ids


def test_build_labels_sets_are_disjoint(labelled):
    P, N, U = labels.index_sets(labelled)
    assert len(P) and len(N) and len(U)
    assert not (set(P) & set(N)) and not (set(P) & set(U)) and not (set(N) & set(U))
    assert len(P) + len(N) + len(U) == len(labelled)
    assert not (labelled["in_pos"] & labelled["in_neg"]).any()


def test_derived_features(sample):
    df = features.add_derived_features(sample["table"])
    for c in ("snr_P", "snr_e", "snr_i", "nmaxres", "snr_amp3th", "cos_i"):
        assert c in df.columns
    assert np.allclose(df["snr_P"], df["kep.0.P"] / df["kep.0.P_err"])
    assert np.all(np.abs(df["cos_i"]) <= 1)


def test_physical_cut_and_clean(sample):
    df = features.physical_cut(sample["table"])
    assert (df["kep.0.fmass"] > 0).all() and (df["kep.0.fmass"] <= 1).all()
    assert not (df["kep.0.fmass"] >= 1e15).any()                   # the garbage rows are gone
    assert len(df) < len(sample["table"])
    df.loc[0, "DBIC_K0"] = np.inf
    clean = features.clean_table(df, keep=features.DEFAULT_FEATURES)
    assert not np.isinf(clean["DBIC_K0"]).any()               # inf becomes NaN, the learners impute
    assert "chi2r_jit" in clean.columns


def test_feature_matrix_names_and_errors(labelled):
    X = features.feature_matrix(labelled, features.DEFAULT_FEATURES)
    assert list(X.columns) == [features.safe_name(c) for c in features.DEFAULT_FEATURES]
    assert "DBIC_K1H__0_" in X.columns
    assert X.dtypes.eq("float64").all()
    with pytest.raises(KeyError):
        features.feature_matrix(labelled, ["not_a_column"])
