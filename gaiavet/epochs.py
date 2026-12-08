#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Quality of the epoch astrometry that feeds the orbital fits.

    Every orbit of the catalogue rests on a few tens of transits of the star across the focal plane,
    and every transit on the measurements of nine CCDs. Each CCD measurement carries a processing
    flag (a bitmap), the gate that shortened the exposure for a bright star, and the window class
    that set the size of the read-out window. Which flag values are accepted decides how many
    measurements of a bright star survive to the fit, and a whitelist that is too narrow throws away
    the brightest stars, which are the ones the radial-velocity surveys know best.

    The tools here answer the questions that come before any orbit is fitted. Which flags appear,
    and with which gates, window classes and CCD columns. What fraction of the measurements of each
    star a given whitelist keeps, as a function of magnitude, against a baseline whitelist. How
    many transits are duplicated within a few seconds, which is a book-keeping artefact and not a
    second observation. All functions work on a per-CCD table (one row per source, transit and CCD)
    with the column names given as arguments, so none of them depends on an internal format.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Gaia (E)DR3 photometric zero points in the Vega system (Riello et al. 2021)
ZERO_POINTS = {"g": 25.6873668671, "bp": 25.3385422158, "rp": 24.7478955012}


# ----------------------------------------------------------------------------------------------
# Table preparation
# ----------------------------------------------------------------------------------------------
def flux_to_magnitude(flux, flux_err=None, band="g"):
    """Convert a flux (e-/s) and its error into a magnitude and its error for a Gaia band."""
    if band not in ZERO_POINTS:
        raise ValueError(f"band must be one of {sorted(ZERO_POINTS)}")
    flux = np.asarray(flux, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = -2.5 * np.log10(flux) + ZERO_POINTS[band]
        if flux_err is None:
            return mag
        err = (2.5 / np.log(10)) * np.asarray(flux_err, float) / flux
    return mag, err


def attach_source_columns(transits, sources, fields, key="source_id"):
    """Left-join columns of a per-source table onto a per-transit (or per-CCD) table."""
    for name, tab in (("transits", transits), ("sources", sources)):
        if key not in tab.columns:
            raise ValueError(f"'{key}' missing in {name}")
    missing = [f for f in fields if f not in sources.columns]
    if missing:
        raise ValueError(f"fields missing in sources: {missing}")
    return transits.merge(sources[[key] + list(fields)].drop_duplicates(key), on=key, how="left")


def add_magnitudes(df, bands=("g", "bp", "rp"), flux="phot_{band}_median_flux", flux_err="phot_{band}_mad_flux"):
    """Add mag_<band> and mag_<band>_err from the flux columns, plus the bp_rp colour when both exist."""
    out = df.copy()
    for b in bands:
        fcol, ecol = flux.format(band=b), flux_err.format(band=b)
        if fcol not in out.columns:
            raise ValueError(f"'{fcol}' not in table")
        if ecol in out.columns:
            out[f"mag_{b}"], out[f"mag_{b}_err"] = flux_to_magnitude(out[fcol], out[ecol], b)
        else:
            out[f"mag_{b}"] = flux_to_magnitude(out[fcol], band=b)
    if "mag_bp" in out.columns and "mag_rp" in out.columns:
        out["bp_rp"] = out["mag_bp"] - out["mag_rp"]
    return out


def select(df, columns, values):
    """Filter rows by equality or by an inclusive (low, high) range on one or several columns."""
    if isinstance(columns, str):
        columns, values = [columns], [values]
    if len(columns) != len(values):
        raise ValueError("one value (or range) per column")
    mask = np.ones(len(df), bool)
    for col, val in zip(columns, values):
        if col not in df.columns:
            raise ValueError(f"column '{col}' not in table")
        if isinstance(val, (list, tuple)) and len(val) == 2:
            mask &= (df[col] >= val[0]).to_numpy() & (df[col] <= val[1]).to_numpy()
        else:
            mask &= (df[col] == val).to_numpy()
    return df[mask]


def add_ccd_index(df, n_ccd=9, key=("source_id", "transit_id"), name="ccd_column"):
    """Keep the transits with exactly n_ccd rows and number their rows 1..n_ccd in table order.

    The rows of a transit are stored in the order of the astrometric field, so the index is the
    CCD column (AF1 is the first one and behaves differently, it is the one that defines the window).
    """
    key = list(key)
    g = df.groupby(key, sort=False)
    out = df[g[key[0]].transform("size").to_numpy() == n_ccd].copy()
    out[name] = out.groupby(key, sort=False).cumcount().to_numpy() + 1
    return out


# ----------------------------------------------------------------------------------------------
# Flags against gates, window classes and CCD columns
# ----------------------------------------------------------------------------------------------
def flag_fractions(df, by="gate", flag_col="ccd_flags", top=None):
    """Fraction of the rows of each group (gate, window class, CCD column...) that carry each flag.

    Returns a DataFrame with one row per flag value and one column per group, each column summing
    to one, sorted so that the flags with the largest share in some group come first. With `top`
    only the first `top` flags are kept.
    """
    tab = pd.crosstab(df[flag_col], df[by], normalize="columns")
    tab = tab.loc[tab.max(axis=1).sort_values(ascending=False).index]
    return tab.iloc[:top] if top else tab


def plot_flag_fractions(frac, ax=None, title=None, xlabel=None, annotate=True, min_label=0.02):
    """Stacked bars of `flag_fractions`, one bar per group, one colour per flag."""
    ax = ax or plt.gca()
    x = np.arange(frac.shape[1])
    bottom = np.zeros(frac.shape[1])
    for flag, row in frac.iterrows():
        ax.bar(x, row.to_numpy(), bottom=bottom, label=str(flag))
        if annotate:
            for xi, v, b in zip(x, row.to_numpy(), bottom):
                if v > min_label:
                    ax.text(xi, b + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=7)
        bottom += row.to_numpy()
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in frac.columns])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(xlabel or frac.columns.name)
    ax.set_ylabel("fraction of CCD measurements")
    ax.legend(title=frac.index.name, fontsize=8, loc="upper right")
    if title:
        ax.set_title(title)
    return ax


def flag_counts(df, flag_col="ccd_flags"):
    """Number of rows per flag value, most common first."""
    return df[flag_col].value_counts()


# ----------------------------------------------------------------------------------------------
# Retention of the measurements under a flag whitelist
# ----------------------------------------------------------------------------------------------
def magnitude_bins(lo=2, hi=22, width=2, step=1):
    """Overlapping magnitude bins [m, m + width) every `step`, as (low, high) tuples."""
    return [(m, m + width) for m in np.arange(lo, hi - width + step, step)]


def retention_per_source(df, accepted_flags, flag_col="ccd_flags", key="source_id"):
    """Fraction of the rows of each source whose flag is in `accepted_flags`.

    Returns a DataFrame indexed by source with n_obs, n_accepted and rate (per cent).
    """
    ok = df[flag_col].isin(list(accepted_flags))
    out = pd.DataFrame({"n_obs": df.groupby(key).size(), "n_accepted": ok.groupby(df[key]).sum()})
    out["rate"] = 100 * out["n_accepted"] / out["n_obs"]
    return out


def retention_by_magnitude(df, whitelists, mag_col="mag_g", bins=None, flag_col="ccd_flags", key="source_id"):
    """Per-source retention of several whitelists, in bins of the magnitude of the source.

    Parameters
    ----------
    whitelists : dict
        Name -> iterable of accepted flag values. The first entry is the baseline.
    bins : list of (low, high)
        Magnitude bins, `magnitude_bins()` by default. A source enters a bin when its magnitude is
        in [low, high).

    Returns
    -------
    long : DataFrame with columns whitelist, bin, source_id, n_obs, n_accepted, rate (one row per
           whitelist, bin and source)
    summary : DataFrame with the mean and standard deviation of the rate, the mean number of
              accepted rows and the number of sources per whitelist and bin
    """
    bins = bins or magnitude_bins()
    mag = df.groupby(key)[mag_col].first()
    parts = []
    for name, flags in whitelists.items():
        ret = retention_per_source(df, flags, flag_col, key)
        ret[mag_col] = mag.reindex(ret.index)
        for lo, hi in bins:
            sel = ret[(ret[mag_col] >= lo) & (ret[mag_col] < hi)].copy()
            sel["whitelist"], sel["bin"] = name, f"{lo:g}-{hi:g}"
            parts.append(sel.reset_index())
    long = pd.concat(parts, ignore_index=True)
    summary = (long.groupby(["whitelist", "bin"], sort=False)
               .agg(mean_rate=("rate", "mean"), std_rate=("rate", "std"),
                    mean_accepted=("n_accepted", "mean"), n_sources=("source_id", "size"))
               .reset_index())
    return long, summary


def plot_retention(long, ax=None, colors=None, width=0.8, title=None):
    """Violins of the per-source retention rate per magnitude bin, one colour per whitelist."""
    ax = ax or plt.gca()
    names = list(dict.fromkeys(long["whitelist"]))
    bins = list(dict.fromkeys(long["bin"]))
    colors = colors or [f"C{i}" for i in range(len(names))]
    for k, name in enumerate(names):
        data, pos = [], []
        for j, b in enumerate(bins):
            r = long.loc[(long["whitelist"] == name) & (long["bin"] == b), "rate"].to_numpy()
            if len(r) > 1:
                data.append(r)
                pos.append(j)
        if not data:
            continue
        v = ax.violinplot(data, positions=pos, showmeans=True, showextrema=False, widths=width)
        for body in v["bodies"]:
            body.set_facecolor(colors[k])
            body.set_edgecolor(colors[k])
            body.set_alpha(0.5)
        v["cmeans"].set_color(colors[k])
        ax.plot([], [], color=colors[k], lw=6, alpha=0.5, label=name)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(bins, rotation=45)
    ax.set_xlabel("G magnitude bin")
    ax.set_ylabel("measurements kept per source [%]")
    ax.set_ylim(-2, 102)
    ax.legend(loc="lower left")
    if title:
        ax.set_title(title)
    return ax


# ----------------------------------------------------------------------------------------------
# Duplicated transits
# ----------------------------------------------------------------------------------------------
def duplicate_transits(df, time_col="time_day_since_ref_epoch", key="source_id", transit_col="transit_id",
                       threshold_s=100):
    """Transits of the same source closer in time than `threshold_s` seconds.

    Works on any table with one or more rows per transit (the rows are first reduced to one per
    source and transit). Returns a per-source DataFrame (n_transits, n_duplicates, fraction in per
    cent) and the table of the duplicated transits with the time gap to the previous one.
    """
    t = df.drop_duplicates([key, transit_col])[[key, transit_col, time_col]]
    t = t.sort_values([key, time_col]).copy()
    t["delta_t_s"] = t.groupby(key)[time_col].diff() * 86400
    t["is_duplicate"] = t["delta_t_s"].between(0, threshold_s)
    per_source = t.groupby(key).agg(n_transits=(transit_col, "size"), n_duplicates=("is_duplicate", "sum"))
    per_source["fraction"] = 100 * per_source["n_duplicates"] / per_source["n_transits"]
    return per_source, t[t["is_duplicate"]].drop(columns="is_duplicate")


def duplicates_by_magnitude(df, mag_col="mag_g", bins=None, key="source_id", **kw):
    """Per magnitude bin, the per-source duplicate fractions and the share of sources with any duplicate."""
    bins = bins or magnitude_bins()
    per_source, _ = duplicate_transits(df, key=key, **kw)
    per_source[mag_col] = df.groupby(key)[mag_col].first().reindex(per_source.index)
    rows, fractions = [], {}
    for lo, hi in bins:
        sel = per_source[(per_source[mag_col] >= lo) & (per_source[mag_col] < hi)]
        label = f"{lo:g}-{hi:g}"
        fractions[label] = sel["fraction"].to_numpy()
        rows.append({"bin": label, "n_sources": len(sel),
                     "sources_with_duplicates": 100 * (sel["n_duplicates"] > 0).mean() if len(sel) else np.nan,
                     "mean_fraction": sel["fraction"].mean() if len(sel) else np.nan})
    return pd.DataFrame(rows), fractions
