#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Shared fixtures: a synthetic candidate table with its anchor catalogues, and the same table
    after the derived features, the physical cut and the labels. Everything is random with a fixed
    seed, so the tests are fast and reproducible and need no Gaia product.
"""

import pytest

from gaiavet import make_synthetic_sample, features, labels


@pytest.fixture(scope="session")
def sample():
    return make_synthetic_sample(n_sources=3000, seed=0)


@pytest.fixture(scope="session")
def labelled(sample):
    df = features.add_derived_features(sample["table"])
    df = features.physical_cut(df)
    df = features.clean_table(df, keep=features.DEFAULT_FEATURES)
    neg = {"drift": labels.filter_anchors(sample["drift"]), "flat": labels.filter_anchors(sample["flat"])}
    return labels.build_labels(df, labels.filter_anchors(sample["orbit"]), neg)
