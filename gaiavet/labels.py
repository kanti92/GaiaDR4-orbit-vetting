#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Labels for the real-vs-spurious problem.

    The anchors are external catalogues of sources with an independent (radial-velocity) orbit or
    with an independent proof that the astrometric orbit is spurious (long-period drifts fitted as
    short-period aliases, flat RV stars). A positive is not a listed orbit, it is a RECOVERED orbit,
    the fitted period must agree with the catalogue period and the fitted astrometric amplitude must
    be at least the RV lower bound a sin i. Everything that is neither a positive nor a negative is
    unlabeled, and it is NOT a clean negative pool (it is enriched in unconfirmed companions), which
    is why the scoring is done in the positive-unlabeled framework (see pu.py).
"""

import numpy as np
import pandas as pd


def filter_anchors(cat, footprint_col="in_footprint", null_col="in_singlestar"):
    """Keep the anchors inside the footprint and drop those fitted as single stars.

    A single-star fit is neither a real orbit nor a spurious one, so it must not enter the labels.
    Columns that are absent are ignored.
    """
    d = cat
    if footprint_col in d.columns:
        d = d[d[footprint_col].astype(bool)]
    if null_col in d.columns:
        d = d[~d[null_col].astype(bool)]
    return d.reset_index(drop=True)


def membership_flags(df, catalogs, prefix="in_"):
    """Add one boolean column per catalogue telling whether each source_id of ``df`` is in it.

    Parameters
    ----------
    df : DataFrame with a 'source_id' column.
    catalogs : dict {name: DataFrame with 'source_id'}.
    """
    sid = df["source_id"].astype(str)
    out = df.copy()
    for name, cat in catalogs.items():
        out[f"{prefix}{name}"] = sid.isin(set(cat["source_id"].astype(str))).to_numpy()
    return out


def genuine_orbit_ids(df, orbit_cat, period_col="kep.0.P", as_col="kep.0.as", fap_col="perio.0.log10fap",
                      cat_period_col="pl_orbper", cat_as_col="pl_assini_mas", tol=0.15, as_frac=1.0,
                      fap_max=None):
    """Source ids of the orbit anchors whose orbit was actually recovered by the astrometric fit.

    A source is genuine if ANY of its catalogued companions satisfies
        |P_fit / P_cat - 1| < tol                        (period agreement)
        as_fit >= as_frac * as_cat                      (amplitude consistency, if both columns exist)
        log10fap < fap_max                              (optional periodogram significance)

    The default tolerance of 15 % (not 10 %) is deliberate, eccentric and partially covered orbits
    legitimately bias the recovered period by about 10 %.
    """
    per = pd.DataFrame({"source_id": orbit_cat["source_id"].astype(str).to_numpy(),
                        "P_cat": pd.to_numeric(orbit_cat[cat_period_col], errors="coerce").to_numpy()})
    if cat_as_col in orbit_cat.columns:
        per["as_cat"] = pd.to_numeric(orbit_cat[cat_as_col], errors="coerce").to_numpy()
    per = per.dropna(subset=["source_id", "P_cat"])

    cols = ["source_id", period_col] + [c for c in (fap_col, as_col) if c in df.columns]
    g = df[cols].copy()
    g["source_id"] = g["source_id"].astype(str)
    m = per.merge(g, on="source_id", how="inner")
    ok = (m[period_col] / m["P_cat"] - 1).abs() < tol
    if fap_max is not None and fap_col in m.columns:
        ok &= m[fap_col] < fap_max
    if as_col in m.columns and "as_cat" in m.columns:
        ok &= pd.to_numeric(m[as_col], errors="coerce") >= as_frac * m["as_cat"]
    return set(m.loc[ok, "source_id"])


def build_labels(df, orbit_cat, negative_cats, **genuine_kwargs):
    """Add the label columns to ``df`` and return it.

    Columns added
    -------------
    in_orbit, in_<neg>...  membership in each anchor catalogue
    genuine_orbit          orbit anchor with a recovered orbit (see genuine_orbit_ids)
    in_neg                 member of any negative catalogue
    in_pos                 genuine_orbit and not in_neg
    """
    cats = {"orbit": orbit_cat, **negative_cats}
    out = membership_flags(df, cats)
    sid = out["source_id"].astype(str)
    out["genuine_orbit"] = sid.isin(genuine_orbit_ids(out, orbit_cat, **genuine_kwargs)).to_numpy()
    out["in_neg"] = np.zeros(len(out), bool)
    for name in negative_cats:
        out["in_neg"] |= out[f"in_{name}"].to_numpy()
    out["in_pos"] = out["genuine_orbit"].to_numpy() & ~out["in_neg"].to_numpy()
    return out


def index_sets(df, pos_col="in_pos", neg_col="in_neg"):
    """Positional indices of the positives, the anchored negatives and the unlabeled rows."""
    pos = df[pos_col].to_numpy(bool)
    neg = df[neg_col].to_numpy(bool) & ~pos
    P_idx = np.where(pos)[0]
    N_idx = np.where(neg)[0]
    U_idx = np.where(~pos & ~neg)[0]
    return P_idx, N_idx, U_idx
