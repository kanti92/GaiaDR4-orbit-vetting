#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import pandas as pd

from gaiavet import orbit_reality as ors


def test_features_for_model_groups():
    k1 = ors.features_for("K1A0")
    k2 = ors.features_for("K2A0")
    assert set(k1) < set(k2) and "kep.1.dnuH3Best" in k2 and "kep.1.dnuH3Best" not in k1


def test_cross_domain_self_labels(sample):
    d = sample["table"].set_index("source_id")
    y = ors.cross_domain_self_labels(d)
    assert set(y.dropna().unique()) == {1.0, -1.0}
    assert y.isna().any()                                     # the disagreements stay unlabeled
    assert (d.loc[y == -1, "kep.0.dnuH3Best"] > ors.DNU_H3_CUT).all()
    assert (d.loc[y == 1, "kep.0.dnuH3Best"] <= ors.DNU_H3_CUT).all()


def test_pipeline_fits_and_calibrates():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0, 1, (400, 4)), columns=list("abcd"))
    X.iloc[:20, 0] = np.nan
    y = (X["a"].fillna(0) + 0.5 * X["b"] + rng.normal(0, 0.5, 400) > 0).astype(int)
    for kind in ("logistic", "lda"):
        pipe = ors.build_pipeline(kind, n_train=len(X)).fit(X, y)
        p = pipe.predict_proba(X)[:, 1]
        assert p.shape == (400,) and p.min() >= 0 and p.max() <= 1
        assert ((p > 0.5) == y).mean() > 0.8


def test_configure_sets_paths(tmp_path):
    ors.configure(tmp_path, merged="m", astrom="a.parquet", known_systems="k",
                  anchor_files={"flat": ["my_flat.parquet"]})
    assert ors.MG == tmp_path / "m" and ors.ASTROM == tmp_path / "a.parquet" and ors.KS == tmp_path / "k"
    assert ors.ANCHOR_FILES["flat"] == ["my_flat.parquet"]
