#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from gaiavet import features, labels, pu


@pytest.fixture(scope="module")
def setup(labelled, sample):
    X = features.feature_matrix(labelled, features.DEFAULT_FEATURES)
    P, N, U = labels.index_sets(labelled)
    fam = pu.make_families(X, names=("hgb", "extratrees"))     # sklearn only, fast
    return X, P, N, U, fam, labelled


def test_families_skip_missing_libraries(setup):
    X = setup[0]
    assert [n for n, _, _ in pu.make_families(X, names=("hgb",))] == ["hgb"]
    with pytest.raises(ValueError):
        pu.make_families(X, names=("nope",))


def test_bagging_scores_only_out_of_bag_rows(setup):
    X, P, N, U, fam, _ = setup
    s, c = pu.run_pu_bagging(fam, P, U, predict_idx=U, N_anchor=N, n_bags=4, seed0=0)
    score = pu.bagged_score(s, c)
    assert np.isnan(score[P]).all() and np.isnan(score[N]).all()        # anchors never scored
    assert np.isfinite(score[U]).mean() > 0.9
    assert np.nanmin(score) >= 0 and np.nanmax(score) <= 1
    assert c[U].max() <= 4


def test_bagging_separates_the_synthetic_populations(setup, sample):
    X, P, N, U, fam, df = setup
    score = pu.score_unlabeled(fam, P, U, N, n_bags=6)
    truth = sample["truth"].to_numpy()
    sid_truth = dict(zip(sample["table"]["source_id"], truth))
    is_real = df["source_id"].map(sid_truth).to_numpy(bool)
    m = np.isfinite(score)
    assert roc_auc_score(is_real[m], score[m]) > 0.8


def test_bagging_is_reproducible(setup):
    X, P, N, U, fam, _ = setup
    a = pu.run_pu_bagging(fam, P, U, U[:200], N_anchor=N, n_bags=3, seed0=1)
    b = pu.run_pu_bagging(fam, P, U, U[:200], N_anchor=N, n_bags=3, seed0=1)
    assert np.allclose(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_cross_validation_and_calibration(setup):
    X, P, N, U, fam, _ = setup
    pos = pu.cv_positives(fam, P, U, N, k=3, n_bags=3, n_eval=500)
    neg = pu.cv_negatives(fam, P, U, N, k=3, n_bags=3)
    assert len(pos["held"]) == len(P) and set(pos["held_idx"]) == set(P)
    assert len(neg["held"]) == len(N) and set(neg["held_idx"]) == set(N)
    assert 0 <= pos["auroc"] <= 1
    assert np.nanmedian(pos["held"]) > np.nanmedian(neg["held"])

    cal = pu.fit_calibration(pos["held"], neg["held"])
    x = np.linspace(0, 1, 11)
    p = pu.apply_calibration(cal, x)
    assert np.all(np.diff(p) >= 0) and p.min() >= 0 and p.max() <= 1
    assert np.isnan(pu.apply_calibration(cal, np.array([np.nan, 0.5]))[0])
    p_pos, p_neg = pu.honest_calibration(pos["held"], neg["held"], k=3)
    assert len(p_pos) <= len(P) and len(p_neg) <= len(N)

    curve = pu.completeness_contamination(p_pos, p_neg)
    assert list(curve.columns) == ["threshold", "completeness", "contamination", "n_pos_kept", "n_neg_kept"]
    assert np.all(np.diff(curve["completeness"]) <= 0) and np.all(np.diff(curve["contamination"]) <= 0)


def test_score_one_and_fit_single(setup):
    X, P, N, U, fam, _ = setup
    v = pu.score_one(fam, int(P[0]), P, U, N, n_bags=3)
    assert 0 <= v <= 1
    clf = pu.fit_single(fam[0], P, U, N)
    assert clf.predict_proba(X.iloc[:5]).shape == (5, 2)
