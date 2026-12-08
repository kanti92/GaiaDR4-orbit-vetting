#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import pytest

from gaiavet import GaiaExplorer


@pytest.fixture
def explorer(labelled):
    selected = labelled[labelled["kep.0.snr_as"] > 10]
    return GaiaExplorer(tables={"grouped": labelled, "selected": selected}, reference="grouped")


def test_membership_column_and_accessors(explorer, labelled):
    g = explorer["grouped"]
    assert "in_selected" in g.columns
    assert g["in_selected"].sum() == len(explorer["selected"])
    assert explorer.table_names == ["grouped", "selected"]
    # the input frame is not modified
    assert "in_selected" not in labelled.columns


def test_rejects_bad_inputs(labelled):
    with pytest.raises(TypeError):
        GaiaExplorer(tables=[labelled])
    with pytest.raises(ValueError):
        GaiaExplorer(tables={"a": labelled.drop(columns="source_id")})
    with pytest.raises(KeyError):
        GaiaExplorer(tables={"a": labelled}, reference="b")


def test_subsample_and_clean(labelled):
    ex = GaiaExplorer(tables={"grouped": labelled}, n=500, random_state=0)
    assert len(ex["grouped"]) == 500
    ex.clean(name="grouped", verbose=False)
    num = ex["grouped"].select_dtypes("number")
    assert num.isna().sum().sum() == 0


def test_normalize_adds_columns(explorer):
    explorer.normalize(cols=["kep.0.snr_as"], method="log", name="grouped", verbose=False)
    assert "norm_log_kep.0.snr_as" in explorer["grouped"].columns


def test_rows_in_common(explorer):
    common = explorer.rows_in_common("grouped", "selected", verbose=False)
    assert len(common) == len(explorer["selected"])
