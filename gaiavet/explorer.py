#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""GaiaExplorer: exploration and clustering of Gaia orbital-solution tables.

Provides a unified interface to:
  - load and validate multiple named DataFrames (candidates + selection cuts)
  - clean tables (drop NaN/Inf cols & rows, extreme values, impute)
  - inspect set membership between tables (rows_in_common, rows_not_in_common)
  - recommend and apply per-feature normalisations
  - reduce dimensionality (UMAP) and cluster (EVoC, HDBSCAN, KMeans)
  - quick visualisations (plot_distribution, plot_scatter)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns


class GaiaExplorer:
    """Exploration and clustering pipeline for Gaia orbital-solution tables.

    Manages a set of named DataFrames (no single 'main' — methods that need
    a reference take it explicitly).
    """

    # ──────────────────────────────────────────────────────────────────────
    # Init
    # ──────────────────────────────────────────────────────────────────────
    def __init__(self, tables, n=None, sample_from="grouped",
                 reference=None, random_state=42):
        """
        Parameters
        ----------
        tables : dict {name: DataFrame}
            Named DataFrames. Each must contain a 'source_id' column.
        n : int or None
            If given, randomly subsample the `sample_from` table to `n` rows
            (useful to work locally on a smaller dataset). Other tables are
            left untouched. Ignored if the table already has ≤ n rows.
        sample_from : str
            Name of the table to subsample when `n` is given. Default
            "grouped". Ignored if `n` is None.
        reference : str or None
            If given, add a membership column ``in_{other}`` to this table
            for every OTHER table, with 1/0 telling whether each row's
            `source_id` also appears in `other`. Computed after subsampling,
            so it reflects the sampled rows. Example: with
            reference="grouped" and tables selected/tight, grouped gets
            ``in_selected`` and ``in_tight``.
        random_state : int
            Seed for the subsampling, for reproducibility.

        Raises
        ------
        TypeError  : if tables is not a dict.
        ValueError : if tables is empty or some table is missing 'source_id'.
        Warns      : if the number of columns differs across tables.
        """
        if not isinstance(tables, dict):
            raise TypeError(f"tables must be a dict, got {type(tables).__name__}")
        if not tables:
            raise ValueError("tables dict cannot be empty.")

        for name, df_f in tables.items():
            if not isinstance(df_f, pd.DataFrame):
                raise TypeError(
                    f"tables['{name}'] must be a DataFrame, "
                    f"got {type(df_f).__name__}"
                )
            if "source_id" not in df_f.columns:
                raise ValueError(
                    f"tables['{name}'] must contain a 'source_id' column."
                )

        # Single warning if column counts differ
        col_counts = {name: len(df.columns) for name, df in tables.items()}
        if len(set(col_counts.values())) > 1:
            parts = [f"{name} has {n}" for name, n in col_counts.items()]
            print(f"\033[1mWarning:\033[0m Different number of columns "
                  f"between tables: {', '.join(parts)}.")

        self.tables = {k: v.copy() for k, v in tables.items()}

        # Optional random subsample of a single table (work locally on less data)
        if n is not None:
            if sample_from not in self.tables:
                raise KeyError(
                    f"Unknown sample_from '{sample_from}'. "
                    f"Available: {self.table_names}"
                )
            df_s = self.tables[sample_from]
            if len(df_s) > n:
                self.tables[sample_from] = df_s.sample(
                    n=n, random_state=random_state
                ).reset_index(drop=True)
                print(f"Subsampled '{sample_from}': {n:,} rows "
                      f"(from {len(df_s):,}).")

        # Optional membership columns on the reference table
        if reference is not None:
            if reference not in self.tables:
                raise KeyError(
                    f"Unknown reference '{reference}'. "
                    f"Available: {self.table_names}"
                )
            ref_df = self.tables[reference]
            others = [nm for nm in self.tables if nm != reference]
            for nm in others:
                other_ids = set(self.tables[nm]["source_id"])
                col = f"in_{nm}"
                ref_df[col] = ref_df["source_id"].isin(other_ids).astype(int)
                print(f"'{reference}': added column '{col}' "
                      f"({int(ref_df[col].sum()):,}/{len(ref_df):,} rows in "
                      f"'{nm}').")

    # ──────────────────────────────────────────────────────────────────────
    # Accessors
    # ──────────────────────────────────────────────────────────────────────
    @property
    def table_names(self):
        """List of all table names."""
        return list(self.tables.keys())

    def __getitem__(self, name):
        """Shortcut: cl['selected'] == cl.tables['selected']."""
        return self.tables[name]

    # ──────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _get_color(i):
        """Distinct color for index i. Cycles tab20 + tab20b + tab20c (60 unique)."""
        cmaps = [plt.cm.tab20, plt.cm.tab20b, plt.cm.tab20c]
        cmap = cmaps[(i // 20) % 3]
        return cmap((i % 20) / 20)

    def _resolve_names(self, name):
        """Resolve `name` argument into a list of table names."""
        if name == "all":
            return list(self.tables.keys())
        if isinstance(name, str):
            if name not in self.tables:
                raise KeyError(
                    f"Unknown table '{name}'. Available: {self.table_names}"
                )
            return [name]
        if isinstance(name, (list, tuple)):
            names = list(name)
            for n in names:
                if n not in self.tables:
                    raise KeyError(
                        f"Unknown table '{n}'. Available: {self.table_names}"
                    )
            return names
        raise TypeError(
            f"name must be str, list or tuple, got {type(name).__name__}"
        )

    @staticmethod
    def _broadcast(value, n, default=None):
        """Broadcast scalar/list `value` to a list of length n."""
        if value is None:
            return [default] * n
        if isinstance(value, (list, tuple)):
            if len(value) != n:
                raise ValueError(f"Expected length {n}, got {len(value)}")
            return list(value)
        return [value] * n

    @staticmethod
    def _apply_scale(ax, axis, scale):
        """Apply x or y scale to `ax`. Handles symlog (with linthresh)."""
        if scale is None:
            return
        if scale == "symlog":
            if axis == "x":
                ax.set_xscale("symlog", linthresh=1)
            else:
                ax.set_yscale("symlog", linthresh=1)
        else:
            if axis == "x":
                ax.set_xscale(scale)
            else:
                ax.set_yscale(scale)

    # ──────────────────────────────────────────────────────────────────────
    # Cleaning
    # ──────────────────────────────────────────────────────────────────────
    def clean(
        self,
        name="all",
        max_nan_col_pct=50,
        max_nan_row_pct=50,
        max_abs=1e15,
        extreme_cols=None,
        reference=None,
        verbose=True,
    ):
        """Clean one or every table.

        Actions per table:
          1. Drop columns with > max_nan_col_pct of NaN/Inf.
          2. Drop rows with > max_nan_row_pct of NaN/Inf.
          3. Drop rows where any numeric column has |value| > max_abs.
          4. Fill remaining NaN in numeric columns with the column mean.

        Parameters
        ----------
        name : str
            Table to clean ('all' for every table).
        max_nan_col_pct, max_nan_row_pct : float
            Drop thresholds (%) for columns and rows.
        max_abs : float
            Absolute-value cap. Rows with any column above are dropped.
        extreme_cols : list or None
            Columns checked for extreme values. If None, all numeric.
        reference : str or None
            If given, after cleaning every other table is filtered so its
            source_ids exist in `reference`.
        verbose : bool
            Print summary per cleaned table.
        """

        if name == "all":
            tables_to_clean = list(self.tables.keys())
        else:
            if name not in self.tables:
                raise KeyError(
                    f"Unknown table '{name}'. Available: {self.table_names}"
                )
            tables_to_clean = [name]

        def _clean_one(df, label):
            n_rows0 = len(df)
            n_cols0 = len(df.columns)

            if verbose:
                print(f"\n{label}:")
                print(f"  Initial shape: {n_rows0:,} rows × {n_cols0} columns")

            df_clean = df.replace([np.inf, -np.inf], np.nan)

            # 1) Drop high-NaN columns
            col_nan_pct = df_clean.isna().mean() * 100
            cols_to_drop = [c for c in col_nan_pct[col_nan_pct > max_nan_col_pct].index
                            if c != "source_id"]
            df_clean = df_clean.drop(columns=cols_to_drop)

            # 2) Drop high-NaN rows
            row_nan_pct = df_clean.isna().mean(axis=1) * 100
            df_clean = df_clean.loc[row_nan_pct <= max_nan_row_pct].reset_index(drop=True)
            n_rows_after_nan = len(df_clean)

            # 3) Drop rows with |x| > max_abs
            cols_check = extreme_cols
            if cols_check is None:
                cols_check = df_clean.select_dtypes("number").columns.tolist()
            cols_check = [c for c in cols_check
                          if c in df_clean.columns and c != "source_id"]
            numeric = df_clean[cols_check]
            extreme = (numeric.abs() > max_abs).any(axis=1)
            n_extreme = int(extreme.sum())
            if extreme.any():
                df_clean = df_clean.loc[~extreme].reset_index(drop=True)

            # 4) Fill remaining NaN with column mean
            numeric_cols = [c for c in df_clean.select_dtypes("number").columns
                            if c != "source_id"]
            n_nan_rows = int(df_clean[numeric_cols].isna().any(axis=1).sum())
            n_cells_filled = int(df_clean[numeric_cols].isna().sum().sum())
            if n_cells_filled > 0:
                df_clean[numeric_cols] = df_clean[numeric_cols].fillna(
                    df_clean[numeric_cols].mean()
                )

            n_final = len(df_clean)

            if verbose:
                print(f"  Cols dropped (>{max_nan_col_pct}% NaN/Inf): "
                      f"{len(cols_to_drop)}/{n_cols0} "
                      f"({len(cols_to_drop)/n_cols0:.1%})")
                print(f"  Rows dropped (>{max_nan_row_pct}% NaN/Inf): "
                      f"{n_rows0 - n_rows_after_nan:,}/{n_rows0:,} "
                      f"({(n_rows0 - n_rows_after_nan)/n_rows0:.1%})")
                print(f"  Rows dropped (|x| > {max_abs:.0e}): "
                      f"{n_extreme:,}/{n_rows_after_nan:,} "
                      f"({n_extreme/max(n_rows_after_nan,1):.2%})")
                if n_nan_rows > 0:
                    print(f"  Remaining NaN: {n_nan_rows:,} rows "
                          f"({n_cells_filled:,} cells) → filled with column mean")
                else:
                    print("  Remaining NaN: none")
                print(f"  Final shape: {n_final:,} rows × {len(df_clean.columns)} cols")

            return df_clean

        # Clean each table
        for n in tables_to_clean:
            self.tables[n] = _clean_one(self.tables[n], n)

        # Consistency check vs reference
        if reference is not None:
            if reference not in self.tables:
                raise KeyError(
                    f"Unknown reference '{reference}'. "
                    f"Available: {self.table_names}"
                )
            ref_ids = set(self.tables[reference]["source_id"])
            targets = [n for n in tables_to_clean if n != reference]
            if targets:
                if verbose:
                    print(f"\nConsistency check (rows must exist in '{reference}'):")
                for n in targets:
                    df_f = self.tables[n]
                    before = len(df_f)
                    keep_mask = df_f["source_id"].isin(ref_ids)
                    n_extra = (~keep_mask).sum()
                    if n_extra > 0:
                        self.tables[n] = df_f.loc[keep_mask].reset_index(drop=True)
                        if verbose:
                            print(f"  {n}: {n_extra:,} rows not in '{reference}' "
                                  f"→ removed. "
                                  f"Final: {len(self.tables[n]):,}/{before:,}")
                    else:
                        if verbose:
                            print(f"  {n}: OK ({before:,} rows, all in '{reference}')")

    # ──────────────────────────────────────────────────────────────────────
    # Set operations
    # ──────────────────────────────────────────────────────────────────────
    def rows_in_common(self, *names, from_table=None, return_table=True, verbose=True):
        """Return rows whose source_id appears in ALL specified tables.

        Parameters
        ----------
        *names : str
            Table names. Use "all" (single arg) for every table.
        from_table : str or None
            Table from which to take the rows. Default = first specified.
        return_table : bool
            If False, only prints info; returns None.
        verbose : bool
        """
        if len(names) == 0:
            raise ValueError(
                "in_common needs at least one table name (or 'all'). "
                f"Available: {self.table_names}"
            )

        if len(names) == 1 and names[0] == "all":
            names = tuple(self.tables.keys())
        elif len(names) == 1:
            raise ValueError(
                f"Need at least 2 table names for an intersection "
                f"(got 1: '{names[0]}'). Use 'all' to intersect every table."
            )

        for n in names:
            if n not in self.tables:
                raise KeyError(
                    f"Unknown table '{n}'. Available: {self.table_names}"
                )

        if from_table is None:
            src = names[0]
        else:
            if from_table not in self.tables:
                raise KeyError(
                    f"Unknown from_table '{from_table}'. "
                    f"Available: {self.table_names}"
                )
            if from_table not in names:
                raise ValueError(
                    f"from_table '{from_table}' must be one of the "
                    f"compared tables: {list(names)}"
                )
            src = from_table

        if len(names) == 1:
            result = self.tables[src].copy()
            if verbose:
                print(f"Rows in '{src}': {len(result):,}")
            return result if return_table else None

        common_ids = set(self.tables[names[0]]["source_id"])
        for n in names[1:]:
            common_ids &= set(self.tables[n]["source_id"])

        result = self.tables[src].loc[
            self.tables[src]["source_id"].isin(common_ids)
        ].reset_index(drop=True)

        if verbose:
            sizes = ", ".join(f"{n}={len(self.tables[n]):,}" for n in names)
            print(f"Rows in common between [{', '.join(names)}]: "
                  f"{len(result):,} (from '{src}', sizes: {sizes})")

        return result if return_table else None

    def rows_not_in_common(self, *names, from_table=None,
                            return_table=True, verbose=True):
        """Return rows from listed tables NOT in the intersection.

        Parameters
        ----------
        *names : str
            Table names. Use "all" for every table.
        from_table : str or None
            If None, concatenates non-common rows from all listed tables
            (with a `_source_table` column). If given, returns only rows
            from that table.
        return_table : bool
        verbose : bool
        """
        if len(names) == 0:
            raise ValueError(
                "rows_not_in_common needs at least one table name (or 'all'). "
                f"Available: {self.table_names}"
            )

        if len(names) == 1 and names[0] == "all":
            names = tuple(self.tables.keys())
        elif len(names) == 1:
            raise ValueError(
                f"Need at least 2 table names (got 1: '{names[0]}'). "
                f"Use 'all' to compare against every table."
            )

        for n in names:
            if n not in self.tables:
                raise KeyError(
                    f"Unknown table '{n}'. Available: {self.table_names}"
                )

        if from_table is not None:
            if from_table not in self.tables:
                raise KeyError(
                    f"Unknown from_table '{from_table}'. "
                    f"Available: {self.table_names}"
                )
            if from_table not in names:
                raise ValueError(
                    f"from_table '{from_table}' must be one of the "
                    f"compared tables: {list(names)}"
                )

        if len(names) == 1:
            empty = self.tables[names[0]].iloc[0:0].copy()
            if from_table is None:
                empty["_source_table"] = pd.Series(dtype=str)
            if verbose:
                print(f"Only one table ('{names[0]}') — nothing 'not in common'.")
            return empty if return_table else None

        common_ids = set(self.tables[names[0]]["source_id"])
        for n in names[1:]:
            common_ids &= set(self.tables[n]["source_id"])

        if from_table is not None:
            t = self.tables[from_table]
            result = t.loc[~t["source_id"].isin(common_ids)].reset_index(drop=True)
            if verbose:
                sizes = ", ".join(f"{n}={len(self.tables[n]):,}" for n in names)
                print(f"Rows of '{from_table}' NOT in intersection of "
                      f"[{', '.join(names)}]: {len(result):,}  (sizes: {sizes})")
            return result if return_table else None

        parts = []
        for n in names:
            t = self.tables[n]
            not_common = t.loc[~t["source_id"].isin(common_ids)].copy()
            not_common["_source_table"] = n
            parts.append(not_common)
        result = pd.concat(parts, ignore_index=True)

        if verbose:
            sizes = ", ".join(f"{n}={len(self.tables[n]):,}" for n in names)
            print(f"Non-common rows across [{', '.join(names)}]: "
                  f"{len(result):,}  (sizes: {sizes})")
            per_table = result["_source_table"].value_counts()
            for n in names:
                print(f"  from '{n}': {per_table.get(n, 0):,}")

        return result if return_table else None

    # ──────────────────────────────────────────────────────────────────────
    # Region selection
    # ──────────────────────────────────────────────────────────────────────
    def select_region(
        self,
        name,
        x, y,
        x_range,
        y_range,
        region_name,
        as_int=False,
        overwrite=False,
        plot=False,
        highlight=False,
        x_scale=None,
        y_scale=None,
        region_color="red",
        figsize=None,
        verbose=True,
    ):
        """Flag points falling inside a rectangular region of (x, y) space.

        Adds a new boolean column `region_name` to the chosen table(s),
        with True/1 for points inside the rectangle and False/0 otherwise.
        Call multiple times with different `region_name`s to define several
        regions on the same table.

        Parameters
        ----------
        name : str or list or "all"
            Table(s) where the column will be added. Tables missing `x` or
            `y` columns are skipped.
        x, y : str
            Column names for the axes.
        x_range, y_range : (min, max)
            Ranges on each axis (order normalised internally).
        region_name : str
            Name of the new column.
        as_int : bool
            True → 0/1 (int). False (default) → True/False (bool).
        overwrite : bool
            If a column with `region_name` already exists, raise unless True.
        plot : bool
            If True, produce a scatter plot per affected table showing the
            region overlaid as a dashed rectangle.
        x_scale, y_scale : {"log", "symlog", None}
            Axis scales for the plot (only used when plot=True).
        region_color : str
            Colour used for the highlighted points and the rectangle outline.
        figsize : (w, h) or None
            Figure size for the plot. If None, auto-compute.
        verbose : bool
            Print how many points fall in the region per table.
        """
        names = self._resolve_names(name)

        x_min, x_max = min(x_range), max(x_range)
        y_min, y_max = min(y_range), max(y_range)

        applied_to = []
        for nm in names:
            df = self.tables[nm]
            if x not in df.columns or y not in df.columns:
                if verbose:
                    print(f"\033[1mWarning:\033[0m '{nm}' missing '{x}' or "
                          f"'{y}', skipped.")
                continue
            if region_name in df.columns and not overwrite:
                raise ValueError(
                    f"Column '{region_name}' already exists in '{nm}'. "
                    f"Use overwrite=True to replace it."
                )

            mask = (
                (df[x] >= x_min) & (df[x] <= x_max)
                & (df[y] >= y_min) & (df[y] <= y_max)
            )
            df[region_name] = mask.astype(int) if as_int else mask.values
            applied_to.append(nm)

            if verbose:
                n_in = int(mask.sum())
                print(f"  {nm}: region '{region_name}' captures "
                      f"{n_in:,}/{len(df):,} ({n_in/max(len(df),1):.1%}) "
                      f"points in box "
                      f"{x} ∈ [{x_min:g}, {x_max:g}],  "
                      f"{y} ∈ [{y_min:g}, {y_max:g}]")

        # ── Optional plot per affected table ──────────────────────────────
        if plot and applied_to:
            from matplotlib.patches import Rectangle

            n_plots = len(applied_to)
            n_cols = min(3, n_plots)
            n_rows = int(np.ceil(n_plots / n_cols))
            if figsize is None:
                figsize = (5 * n_cols, 4 * n_rows)

            _, axes = plt.subplots(n_rows, n_cols, figsize=figsize,
                                   squeeze=False)
            flat = axes.flatten()

            for i, nm in enumerate(applied_to):
                ax = flat[i]
                df = self.tables[nm]

                # Background: all points
                n_in = int(df[region_name].astype(bool).sum())
                ax.scatter(df[x], df[y], s=1, c="lightgray", alpha=0.25,
                           label=f"all ({len(df):,})")

                # Highlighted points inside the region (optional)
                if highlight:
                    in_region = df[df[region_name].astype(bool)]
                    ax.scatter(in_region[x], in_region[y],
                               s=4, c=region_color, alpha=0.6,
                               label=f"{region_name} ({n_in:,})")

                # Rectangle overlay (just lines, no fill)
                rect = Rectangle(
                    (x_min, y_min), x_max - x_min, y_max - y_min,
                    fill=False, edgecolor=region_color,
                    linewidth=1.8, linestyle="--",
                    label=None if highlight else f"{region_name} ({n_in:,})",
                )
                ax.add_patch(rect)

                self._apply_scale(ax, "x", x_scale)
                self._apply_scale(ax, "y", y_scale)
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                ax.set_title(f"{nm}: {region_name}")
                ax.legend(markerscale=3, fontsize=8, loc="best")

            for ax in flat[n_plots:]:
                ax.axis("off")

            plt.tight_layout()
            plt.show()

    # ──────────────────────────────────────────────────────────────────────
    # Normalization
    # ──────────────────────────────────────────────────────────────────────
    def recommend_normalization(
        self,
        cols="all",
        name="all",
        pool=True,
        skew_threshold=1.0,
        kurt_threshold=5.0,
        decades_threshold=1.5,
        max_discrete_unique=10,
        near_constant_frac=0.9,
        verbose=True,
    ):
        """Inspect each feature and recommend a normalization method.

        For every column the (finite, non-NaN) values are pooled across the
        named tables, summary statistics are computed, and one of the
        ``normalize`` methods is suggested together with a short reason. The
        goal is a normalization that keeps each feature's structure (so
        UMAP/EVoC see real correlations) without losing rows or letting a
        single heavy-tailed feature dominate the Euclidean metric.

        Returns
        -------
        dict {col: method}
            Ready to pass straight to ``normalize(method=...)``. Constant
            columns (method ``"none"``) are reported but excluded from the
            dict, since they carry no information for clustering.

        Parameters
        ----------
        cols : str or list of str
            Column(s) to inspect. ``"all"`` uses the numeric columns shared
            by all named tables.
        name : str | list | "all"
            Table(s) whose values are pooled to compute the statistics.
        pool : bool
            If True, pool all named tables; if False, use only the first.
        skew_threshold : float
            |skew| above this flags an asymmetric (one-sided) tail → a log
            step is recommended.
        kurt_threshold : float
            Excess kurtosis above this flags heavy (possibly symmetric) tails
            → a log step is recommended even when skew is near zero.
        decades_threshold : float
            Dynamic range (orders of magnitude) above this → a log step is
            recommended.
        max_discrete_unique : int
            Columns with ≤ this many unique values are treated as discrete.
        near_constant_frac : float
            If a single value holds ≥ this fraction of the (non-NaN) rows, the
            column is flagged "none" (near-constant → almost no information,
            e.g. DBIC_K1 which is ~0 for almost all rows in K1A0).
        verbose : bool
            If True, print the per-feature report.

        Decision logic (per column)
        ----------------------------
        - 1 unique value          → "none" (drop it).
        - 2 unique values         → "minmax" (binary).
        - ≤ max_discrete_unique   → "robust" (discrete, outlier-safe).
        - ≥ near_constant_frac at one value → "signed_floor_log_robust" if the
          non-mode tail still spans ≥ decades_threshold decades (real signal,
          e.g. DBIC_K1), else "none" (near-constant, drop it).
        - has negatives           → "signed_log_robust" if heavy-tailed/wide,
                                     "standard" if ~symmetric,
                                     else "robust".
        - positive with zeros     → "signed_log_robust" if skewed/wide
                                     (log_robust would drop the zeros as NaN),
                                     else "robust".
        - strictly positive       → "log_robust" if wide range or right-skew,
                                     else "robust".
        """
        def _skew(a):
            """Fisher-Pearson skewness (numpy-only, no scipy dependency)."""
            a = np.asarray(a, dtype=float)
            if a.size < 3:
                return 0.0
            d = a - a.mean()
            m2 = np.mean(d**2)
            if m2 == 0:
                return 0.0
            return float(np.mean(d**3) / m2**1.5)

        def _excess_kurt(a):
            """Excess kurtosis (0 for a normal); a tail-heaviness measure."""
            a = np.asarray(a, dtype=float)
            if a.size < 4:
                return 0.0
            d = a - a.mean()
            m2 = np.mean(d**2)
            if m2 == 0:
                return 0.0
            return float(np.mean(d**4) / m2**2 - 3.0)

        names = self._resolve_names(name)

        # Resolve "all" → numeric columns common to all named tables
        if isinstance(cols, str):
            if cols == "all":
                common = None
                for nm in names:
                    num = set(self.tables[nm].select_dtypes("number").columns)
                    common = num if common is None else (common & num)
                cols = sorted(common or [])
            else:
                cols = [cols]

        def _fmt(x):
            """Compact float formatting."""
            if x is None or (isinstance(x, float) and np.isnan(x)):
                return "—"
            ax = abs(x)
            if ax != 0 and (ax < 1e-3 or ax >= 1e5):
                return f"{x:.2e}"
            return f"{x:.3g}"

        recommendations = {}
        per_col_method = {}   # includes "none", aligned to cols order
        dropped = []

        if verbose:
            tag = f"pool={pool}, {len(names)} table(s): {', '.join(names)}"
            print(f"\n\033[1mNormalization recommendations\033[0m ({tag})")
            print("=" * 72)

        for c in cols:
            parts = []
            for nm in names:
                if c not in self.tables[nm].columns:
                    continue
                v = self.tables[nm][c].replace([np.inf, -np.inf], np.nan).dropna()
                if len(v):
                    parts.append(v)
                if not pool:
                    break
            if not parts:
                if verbose:
                    print(f"\n● {c}\n    \033[1mWarning:\033[0m not found / "
                          f"all-NaN — skipped.")
                continue
            v = pd.concat(parts, ignore_index=True)

            n = len(v)
            n_neg = int((v < 0).sum())
            n_zero = int((v == 0).sum())
            n_le0 = n_neg + n_zero
            pct_le0 = 100 * n_le0 / n
            mn, mx, med = float(v.min()), float(v.max()), float(v.median())
            nunique = int(v.nunique())
            # fracción del valor más repetido (para detectar casi-constantes)
            vc = v.value_counts()
            mode_val = float(vc.index[0]) if len(vc) else float("nan")
            mode_frac = float(vc.iloc[0] / n) if (len(vc) and n) else 0.0
            # estructura de la cola NO-moda: ¿hay señal aunque sea casi-constante?
            non_mode = v[v != mode_val]
            tail_n = int(len(non_mode))
            tail_decades = 0.0
            tmag = non_mode.abs()
            tmag = tmag[tmag > 0]
            if len(tmag) > 1:
                t_lo, t_hi = tmag.quantile(0.01), tmag.quantile(0.99)
                tail_decades = float(np.log10(t_hi / t_lo)) if t_lo > 0 else 0.0
            sk = _skew(v.values)
            kurt = _excess_kurt(v.values)

            has_neg = n_neg > 0
            has_zero = n_zero > 0

            # Dynamic range in orders of magnitude, measured on the q01–q99
            # span of the positive values so a single tiny/near-zero value
            # can't inflate it.
            pos = v[v > 0]
            p_hi = None
            if len(pos) > 1:
                p_lo, p_hi = pos.quantile(0.01), pos.quantile(0.99)
                decades = float(np.log10(p_hi / p_lo)) if p_lo > 0 else 0.0
            else:
                decades = 0.0
            heavy_tail = abs(sk) >= skew_threshold or kurt >= kurt_threshold

            # ── Decision tree ─────────────────────────────────────────────
            if nunique <= 1:
                method = "none"
                reason = ("constant column (1 unique value) — carries no "
                          "information; consider dropping it.")
            elif nunique == 2:
                method = "minmax"
                reason = ("binary (2 unique values) — minmax maps it to "
                          "[0, 1]; a log/scale step is meaningless.")
            elif nunique <= max_discrete_unique:
                method = "robust"
                reason = (f"discrete ({nunique} unique values) — robust "
                          f"(median/IQR) scales it without assuming a "
                          f"continuous distribution and resists outliers.")
            elif mode_frac >= near_constant_frac:
                if tail_n >= 50 and tail_decades >= decades_threshold:
                    method = "signed_floor_log_robust"
                    reason = (f"near-constant: {100*mode_frac:.1f}% at "
                              f"{_fmt(mode_val)}, but the other {tail_n:,} values "
                              f"form a tail spanning ~{tail_decades:.1f} decades "
                              f"→ keep it: zeros anchored at 0 and the tail "
                              f"spread on signed log10 (don't drop real signal).")
                else:
                    method = "none"
                    reason = (f"near-constant: {100*mode_frac:.1f}% of values are "
                              f"a single value ({_fmt(mode_val)}) and the rest "
                              f"carry no real tail → almost no information; "
                              f"drop it.")
            elif has_neg:
                if heavy_tail:
                    method = "signed_log_robust"
                    reason = (f"has negatives ({n_neg:,}, "
                              f"{100*n_neg/n:.1f}%) and a heavy tail "
                              f"(skew={sk:.1f}, kurtosis={kurt:.1f}) → signed "
                              f"log compresses the tails while keeping sign "
                              f"and zeros.")
                elif abs(sk) < 0.5:
                    method = "standard"
                    reason = (f"has negatives but is ~symmetric "
                              f"(skew={sk:.2f}) with light tails "
                              f"(kurtosis={kurt:.1f}) → standard (z-score) "
                              f"centers and scales it.")
                else:
                    method = "robust"
                    reason = (f"has negatives, moderate skew (skew={sk:.2f}) "
                              f"and no extreme tail → robust (median/IQR) "
                              f"scales while resisting outliers.")
            elif has_zero:
                sub_one = p_hi is not None and p_hi < 1
                if decades >= decades_threshold and sub_one:
                    method = "floor_log_robust"
                    reason = (f"positive with {n_zero:,} zeros "
                              f"({100*n_zero/n:.1f}%) spanning ~{decades:.1f} "
                              f"decades all below 1 → signed_log (log1p) barely "
                              f"compresses sub-1 values; floor the zeros to a "
                              f"sentinel a decade below the min positive and "
                              f"apply real log10, then robust scaling.")
                elif heavy_tail:
                    method = "signed_log_robust"
                    reason = (f"positive with {n_zero:,} zeros "
                              f"({100*n_zero/n:.1f}%) and a heavy right tail "
                              f"(skew={sk:.1f}, kurtosis={kurt:.1f}) → "
                              f"log_robust would drop the zeros as NaN; "
                              f"signed_log_robust keeps them and compresses "
                              f"the tail.")
                else:
                    method = "robust"
                    reason = (f"positive with zeros but moderate range/skew "
                              f"(skew={sk:.2f}) → robust avoids losing the "
                              f"zeros (no log step).")
            else:  # strictly positive
                if decades >= decades_threshold and heavy_tail:
                    method = "log_robust"
                    reason = (f"strictly positive, spans ~{decades:.1f} "
                              f"decades with a heavy right tail "
                              f"(skew={sk:.1f}, kurtosis={kurt:.1f}) → log "
                              f"compresses the range, robust scales the rest.")
                elif decades >= decades_threshold:
                    method = "log_robust"
                    reason = (f"strictly positive spanning ~{decades:.1f} "
                              f"orders of magnitude → log_robust spreads the "
                              f"range evenly.")
                elif heavy_tail:
                    method = "log_robust"
                    reason = (f"strictly positive with a heavy tail "
                              f"(skew={sk:.1f}, kurtosis={kurt:.1f}) → "
                              f"log_robust reduces the asymmetry.")
                else:
                    method = "robust"
                    reason = (f"positive, narrow range (~{decades:.1f} "
                              f"decades) and light tails (skew={sk:.2f}, "
                              f"kurtosis={kurt:.1f}) → robust is enough; a log "
                              f"step would barely change anything.")

            per_col_method[c] = method
            if method == "none":
                dropped.append(c)
            else:
                recommendations[c] = method

            if verbose:
                stats = (f"n={n:,}  min={_fmt(mn)}  max={_fmt(mx)}  "
                         f"median={_fmt(med)}  skew={sk:.2f}  "
                         f"kurt={kurt:.1f}  ≤0: {n_le0:,} ({pct_le0:.1f}%)  "
                         f"range: {decades:.1f} dec")
                print(f"\n● \033[1m{c}\033[0m")
                print(f"    {stats}")
                print(f"    → \033[1m{method}\033[0m")
                print(f"      {reason}")

        if verbose:
            print("\n" + "=" * 72)
            if dropped:
                print(f"Excluded as non-informative (method 'none'): "
                      f"{', '.join(dropped)}")
            # Ready-to-paste parallel list aligned to the inspected columns
            used = [c for c in cols if c in per_col_method]
            methods_list = [per_col_method[c] for c in used]
            print("\nReady to paste:")
            print(f"features = {used}")
            print(f"normalization = {methods_list}")

        return recommendations

    def normalize(
        self,
        cols,
        method="log",
        name="all",
        pool=True,
        quantile_range=(5, 95),
        n_quantiles=1000,
        output_distribution="uniform",
        plot=False,
        bins=50,
        figsize=None,
        verbose=True,
    ):
        """Add normalized versions of columns to the tables.

        New columns are named ``norm_{method}_{original_column}``,
        e.g. ``norm_log_lin.snr_plx`` or ``norm_log_robust_kep.0.fmass``.
        The original columns are preserved.

        Parameters
        ----------
        cols : str or list of str
            Column name(s) to normalize.
        method : str
            "log"           : log10(x). Non-positive → NaN.
            "signed_log"    : sign(x) · log10(|x| + 1). Works for negatives.
            "minmax"        : (x − min) / (max − min) → [0, 1].
            "standard"      : (x − mean) / std (a.k.a. zscore).
            "robust"        : (x − median) / IQR(quantile_range).
            "log_robust"    : log10 then robust scaling.
            "log_standard"  : log10 then standard scaler.
            "signed_log_robust"   : signed_log then robust scaling. Works
                                    for negatives.
            "signed_log_standard" : signed_log then standard scaler. Works
                                    for negatives.
            "floor_log_robust"    : floor ≤0 to a sentinel (a decade below the
                                    pooled min positive), then log10 + robust.
                                    For non-negative data with zeros spanning
                                    many sub-1 decades, where signed_log (log1p)
                                    can't compress and would leave a spike.
            "floor_log_standard"  : same floor+log10 then standard scaler.
            "signed_floor_log_robust" : sign(x)·log10(|x|/floor) with exact
                                    zeros anchored at 0, then robust. For a
                                    pile of zeros plus a one-sided/heavy tail
                                    (e.g. DBIC_K1: ~0 for most rows, a real
                                    negative tail for a few) — keeps the tail's
                                    structure instead of collapsing to a spike.
            "signed_floor_log_standard" : same then standard scaler.
            "quantile"      : QuantileTransformer (uniform or normal output).
            Aliases: "log10"→"log", "zscore"→"standard",
                     "log10_robust"→"log_robust", "log10_standard"→"log_standard",
                     "slog_robust"→"signed_log_robust",
                     "slog_standard"→"signed_log_standard".
            May also be a dict {col: method} or a list/tuple parallel to
            `cols` to use a different method per column.
        name : str | list | "all"
            Tables to normalize.
        pool : bool
            If True, stats are computed pooling all named tables — so values
            are comparable across tables. If False, per-table stats are used.
        quantile_range : (float, float)
            Percentiles used by 'robust' and 'log_robust'.
        n_quantiles : int
            Number of quantiles used by 'quantile' method.
        output_distribution : {"uniform", "normal"}
            Output of the 'quantile' method.
        plot : bool
            If True, plot the distribution of each normalized column (one
            subplot per column, pooling all normalized tables).
        bins : int
            Number of histogram bins used when ``plot=True``.
        figsize : (float, float) or None
            Figure size for the plot grid. Auto-sized if None.
        verbose : bool
        """
        if isinstance(cols, str):
            cols = [cols]

        # ── Per-column methods ────────────────────────────────────────────
        # `method` may be a single str (applied to all columns), a dict
        # {col: method}, or a list/tuple parallel to `cols`. When it varies
        # per column, group columns by method and process each group with the
        # single-method path below, then make one combined plot.
        if isinstance(method, dict):
            method_map = {c: method[c] for c in cols if c in method}
            missing = [c for c in cols if c not in method]
            if missing:
                raise ValueError(
                    f"No method given for columns: {missing}. "
                    f"Provide one per column or a single method string."
                )
        elif isinstance(method, (list, tuple)):
            if len(method) != len(cols):
                raise ValueError(
                    f"Got {len(method)} methods for {len(cols)} columns; "
                    f"lengths must match."
                )
            method_map = dict(zip(cols, method))
        else:
            method_map = None  # single-method path

        if method_map is not None:
            # Group columns sharing the same method to reuse pooled stats.
            groups = {}
            for c in cols:
                groups.setdefault(method_map[c], []).append(c)

            for m, group_cols in groups.items():
                self.normalize(
                    group_cols, method=m, name=name, pool=pool,
                    quantile_range=quantile_range, n_quantiles=n_quantiles,
                    output_distribution=output_distribution,
                    plot=False, bins=bins, figsize=figsize, verbose=verbose,
                )

            if plot:
                aliases = {
                    "log10": "log", "zscore": "standard",
                    "log10_robust": "log_robust",
                    "log10_standard": "log_standard",
                    "slog_robust": "signed_log_robust",
                    "slog_standard": "signed_log_standard",
                }
                pairs = [(c, aliases.get(method_map[c], method_map[c]))
                         for c in cols]
                self._plot_normalized(
                    pairs, self._resolve_names(name), bins, figsize)
            return

        # Normalise method aliases
        aliases = {
            "log10": "log",
            "zscore": "standard",
            "log10_robust": "log_robust",
            "log10_standard": "log_standard",
            "slog_robust": "signed_log_robust",
            "slog_standard": "signed_log_standard",
        }
        method = aliases.get(method, method)

        valid_methods = {
            "log", "signed_log", "minmax", "standard", "robust",
            "log_robust", "log_standard",
            "signed_log_robust", "signed_log_standard",
            "floor_log_robust", "floor_log_standard",
            "signed_floor_log_robust", "signed_floor_log_standard", "quantile",
        }
        if method not in valid_methods:
            raise ValueError(
                f"Unknown method '{method}'. Use one of {valid_methods}."
            )

        if isinstance(cols, str):
            cols = [cols]

        names = self._resolve_names(name)

        # Decompose method into pre-log step + scaling. ``log_mode`` selects
        # the pre-log transform applied before the scaler:
        #   None         → no log
        #   "log"        → log10(x), ≤0 → NaN
        #   "signed_log" → sign(x)·log10(|x|+1), works for negatives
        log_mode_for = {
            "log_robust": "log", "log_standard": "log",
            "signed_log_robust": "signed_log",
            "signed_log_standard": "signed_log",
            "floor_log_robust": "floor_log",
            "floor_log_standard": "floor_log",
            "signed_floor_log_robust": "signed_floor_log",
            "signed_floor_log_standard": "signed_floor_log",
        }
        log_mode = log_mode_for.get(method)
        scaling_for = {
            "log": None, "signed_log": None,
            "minmax": "minmax", "standard": "standard", "robust": "robust",
            "log_robust": "robust", "log_standard": "standard",
            "signed_log_robust": "robust", "signed_log_standard": "standard",
            "floor_log_robust": "robust", "floor_log_standard": "standard",
            "signed_floor_log_robust": "robust",
            "signed_floor_log_standard": "standard",
            "quantile": "quantile",
        }
        scaling = scaling_for[method]

        # Sentinel floor for "floor_log"/"signed_floor_log": a decade below the
        # smallest NON-ZERO magnitude (pooled across the named tables). For
        # floor_log the zeros become a distinct low level; for signed_floor_log
        # the floor sets the reference so the smallest nonzero magnitude maps to
        # ±1 and exact zeros are anchored at 0.
        floors = {}
        if log_mode in ("floor_log", "signed_floor_log"):
            for c in cols:
                mmins = []
                for nm in names:
                    if c not in self.tables[nm].columns:
                        continue
                    vc = self.tables[nm][c].replace([np.inf, -np.inf], np.nan)
                    mag = vc.abs()
                    mag = mag[mag > 0]
                    if len(mag):
                        mmins.append(float(mag.min()))
                if mmins:
                    floors[c] = min(mmins) / 10.0

        def _maybe_log(series, col=None):
            """Apply the pre-log step selected by ``log_mode``."""
            if log_mode is None:
                return series
            if log_mode == "signed_log":
                return np.sign(series) * np.log10(np.abs(series) + 1)
            if log_mode == "floor_log":
                fl = floors.get(col)
                if fl is None or not np.isfinite(fl) or fl <= 0:
                    # sin positivos válidos → log normal (≤0 → NaN)
                    return pd.Series(
                        np.where(series > 0, np.log10(series), np.nan),
                        index=series.index,
                    )
                # ≤0 → suelo; los NaN reales se quedan NaN (NaN<=0 es False)
                floored = series.mask(series <= 0, fl)
                return pd.Series(np.log10(floored), index=series.index)
            if log_mode == "signed_floor_log":
                fl = floors.get(col)
                if fl is None or not np.isfinite(fl) or fl <= 0:
                    # sin magnitudes válidas → signed_log de respaldo
                    return np.sign(series) * np.log10(np.abs(series) + 1)
                # x≠0 → sign(x)·log10(|x|/floor); x==0 → 0; NaN se queda NaN
                with np.errstate(divide="ignore", invalid="ignore"):
                    out = np.sign(series) * (np.log10(series.abs()) - np.log10(fl))
                out = out.where(series != 0, 0.0)          # ceros anclados en 0
                out = out.where(series.notna(), np.nan)    # preserva NaN reales
                return out
            return pd.Series(
                np.where(series > 0, np.log10(series), np.nan),
                index=series.index,
            )

        # Pooled stats / fitted transformer per column
        pooled_stats = {}
        if pool and scaling is not None:
            for c in cols:
                parts = []
                for nm in names:
                    if c not in self.tables[nm].columns:
                        continue
                    v = self.tables[nm][c].replace(
                        [np.inf, -np.inf], np.nan
                    ).dropna()
                    v = _maybe_log(v, c).dropna()
                    if len(v):
                        parts.append(v)
                if not parts:
                    continue
                vals = pd.concat(parts, ignore_index=True)

                if scaling == "minmax":
                    pooled_stats[c] = {"lo": vals.min(), "hi": vals.max()}
                elif scaling == "standard":
                    pooled_stats[c] = {"mu": vals.mean(), "sd": vals.std()}
                elif scaling == "robust":
                    q_lo, q_hi = quantile_range
                    iqr = vals.quantile(q_hi/100) - vals.quantile(q_lo/100)
                    pooled_stats[c] = {
                        "med": vals.median(),
                        "iqr": iqr if iqr != 0 else 1.0,
                    }
                elif scaling == "quantile":
                    from sklearn.preprocessing import QuantileTransformer
                    qt = QuantileTransformer(
                        n_quantiles=min(n_quantiles, len(vals)),
                        output_distribution=output_distribution,
                    )
                    qt.fit(vals.values.reshape(-1, 1))
                    pooled_stats[c] = {"qt": qt}

        added = {}
        for nm in names:
            df = self.tables[nm]
            for c in cols:
                if c not in df.columns:
                    if verbose:
                        print(f"\033[1mWarning:\033[0m '{c}' not in '{nm}', "
                              f"skipped.")
                    continue
                new_col = f"norm_{method}_{c}"
                x = df[c].replace([np.inf, -np.inf], np.nan)

                # ── Pure-log methods (no scaling step) ────────────────────
                if method == "log":
                    df[new_col] = np.where(x > 0, np.log10(x), np.nan)
                    added.setdefault(nm, []).append(new_col)
                    continue
                if method == "signed_log":
                    df[new_col] = np.sign(x) * np.log10(np.abs(x) + 1)
                    added.setdefault(nm, []).append(new_col)
                    continue

                # ── Optional log step before scaling ──────────────────────
                x_t = _maybe_log(x, c)

                if scaling == "minmax":
                    if pool and c in pooled_stats:
                        lo, hi = pooled_stats[c]["lo"], pooled_stats[c]["hi"]
                    else:
                        lo, hi = x_t.min(), x_t.max()
                    rng = hi - lo if (hi - lo) != 0 else 1.0
                    df[new_col] = (x_t - lo) / rng

                elif scaling == "standard":
                    if pool and c in pooled_stats:
                        mu, sd = pooled_stats[c]["mu"], pooled_stats[c]["sd"]
                    else:
                        mu, sd = x_t.mean(), x_t.std()
                    df[new_col] = (x_t - mu) / (sd if sd != 0 else 1.0)

                elif scaling == "robust":
                    if pool and c in pooled_stats:
                        med, iqr = pooled_stats[c]["med"], pooled_stats[c]["iqr"]
                    else:
                        q_lo, q_hi = quantile_range
                        med = x_t.median()
                        iqr = x_t.quantile(q_hi/100) - x_t.quantile(q_lo/100)
                        if iqr == 0:
                            iqr = 1.0
                    df[new_col] = (x_t - med) / iqr

                elif scaling == "quantile":
                    from sklearn.preprocessing import QuantileTransformer
                    if pool and c in pooled_stats:
                        qt = pooled_stats[c]["qt"]
                    else:
                        valid_vals = x_t.dropna().values
                        if len(valid_vals) == 0:
                            continue
                        qt = QuantileTransformer(
                            n_quantiles=min(n_quantiles, len(valid_vals)),
                            output_distribution=output_distribution,
                        )
                        qt.fit(valid_vals.reshape(-1, 1))
                    result = np.full(len(x_t), np.nan)
                    mask = x_t.notna().values
                    if mask.sum() > 0:
                        result[mask] = qt.transform(
                            x_t[mask].values.reshape(-1, 1)
                        ).flatten()
                    df[new_col] = result

                added.setdefault(nm, []).append(new_col)

        if verbose:
            uses_pool = scaling is not None
            print(f"\nApplied method='{method}' "
                  f"(pool={pool if uses_pool else 'n/a'}):")
            for nm in names:
                if nm in added:
                    print(f"  {nm}: added {len(added[nm])} columns "
                          f"({', '.join(added[nm])})")

        # ── Plot the new normalized distributions ─────────────────────────
        if plot:
            self._plot_normalized(
                [(c, method) for c in cols], names, bins, figsize)

    def _plot_normalized(self, pairs, names, bins=50, figsize=None):
        """Plot normalized-column distributions, one subplot per column.

        Parameters
        ----------
        pairs : list of (col, method)
            Original column name and the method used to normalize it. The
            plotted column is ``norm_{method}_{col}``.
        names : list of str
            Tables to pool when drawing each distribution.
        bins : int
        figsize : (float, float) or None
        """
        n_plots = len(pairs)
        if n_plots == 0:
            return

        n_cols = min(3, n_plots)
        n_rows = int(np.ceil(n_plots / n_cols))
        if figsize is None:
            figsize = (5 * n_cols, 3.5 * n_rows)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize,
                                 squeeze=False)
        flat = axes.flatten()

        for ax, (c, m) in zip(flat, pairs):
            new_col = f"norm_{m}_{c}"
            parts = []
            for nm in names:
                if new_col in self.tables[nm].columns:
                    parts.append(self.tables[nm][new_col])
            if not parts:
                ax.set_title(f"{c}\n(no data)")
                ax.axis("off")
                continue
            vals = pd.concat(parts, ignore_index=True)
            vals = vals.replace([np.inf, -np.inf], np.nan).dropna()

            ax.hist(vals, bins=bins, color="#4878CF",
                    alpha=0.8, edgecolor="white", linewidth=0.3)
            ax.set_title(new_col, fontsize=9)
            ax.set_xlabel("normalized value")
            ax.set_ylabel("count")

        for ax in flat[n_plots:]:
            ax.axis("off")

        fig.suptitle("Normalized distributions", fontsize=12)
        plt.tight_layout()
        plt.show()

    # ──────────────────────────────────────────────────────────────────────
    # Clustering
    # ──────────────────────────────────────────────────────────────────────
    def clustering(
        self,
        names,
        features,
        method="evoc",
        nsamples=None,
        # EVoC params
        noise_level=0.5,
        base_min_cluster_size=100,
        n_neighbors=15,
        min_samples=5,
        n_epochs=50,
        node_embedding_dim=None,
        symmetrize_graph=True,
        # HDBSCAN params
        cluster_selection_epsilon=0.0,
        cluster_selection_method="eom",
        metric="euclidean",
        soft_clustering=False,
        # KMeans params
        n_clusters=8,
        random_state=42,
        plot=False,
        plot_x="umap_0",
        plot_y="umap_1",
        plot_figsize=None,
        verbose=True,
    ):
        """Cluster one or more tables and add the labels as new columns.

        Columns added per table:
          - ``cluster_{method}``       : main cluster label (−1 = noise)
          - ``cluster_{method}_L0/L1…``: hierarchical layers (EVoC only)
          - ``cluster_hdbscan_prob``   : membership probability (HDBSCAN only)

        Parameters
        ----------
        names : str | list | "all"
            Table(s) to cluster. Each is clustered independently.
        features : list of str
            Columns used to build the feature matrix X.
        method : str
            Clustering algorithm: "evoc", "hdbscan" or "kmeans".
        nsamples : int or None
            If given and a table has more rows, randomly subsample this many
            before clustering. Non-sampled rows get NaN in the cluster columns.
        noise_level, base_min_cluster_size, n_neighbors, min_samples,
        n_epochs, node_embedding_dim, symmetrize_graph, random_state :
            EVoC parameters (forwarded to evoc.EVoC).
        cluster_selection_epsilon, cluster_selection_method, metric :
            HDBSCAN parameters (sklearn.cluster.HDBSCAN). HDBSCAN also reuses
            ``base_min_cluster_size`` (→ min_cluster_size) and ``min_samples``,
            and stores a per-point membership probability in
            ``cluster_hdbscan_prob`` (a natural continuous confidence score).
            HDBSCAN is flat: it produces no hierarchical L* layers.
        soft_clustering : bool
            HDBSCAN only. If True, fit with the standalone ``hdbscan`` package
            (``prediction_data=True``) and compute soft membership vectors. A
            NEW table ``'{name}_soft'`` is added to ``self.tables`` with the
            clustered rows plus one column per cluster (``soft_c0…soft_cK``),
            ``soft_label`` (argmax = most likely cluster, incl. for points the
            hard clustering called noise) and ``soft_prob`` (its max). Needs
            ``pip install hdbscan``; heavier than hard clustering (O(n·K)).
        n_clusters : int
            Number of clusters for "kmeans" (sklearn KMeans). KMeans assigns
            every point (no noise/−1) and produces no L* layers. Tip: to get
            the macro UMAP blobs, run with features=["umap_0", "umap_1"].
        plot : bool
            If True, after clustering draw a grid of scatter plots in
            (plot_x, plot_y) space — one panel per hierarchical layer L*,
            coloured by that layer's cluster labels.
        plot_x, plot_y : str
            Columns used for the plot axes (default "umap_0"/"umap_1").
            Raises KeyError if they are not present in a clustered table.
        plot_figsize : (float, float) or None
        verbose : bool
        """
        valid_methods = {"evoc", "hdbscan", "kmeans"}
        if method not in valid_methods:
            raise ValueError(
                f"Unknown method '{method}'. Available: {valid_methods}."
            )

        if method == "evoc":
            import evoc
        elif method == "hdbscan":
            from sklearn.cluster import HDBSCAN
        elif method == "kmeans":
            from sklearn.cluster import KMeans

        table_names = self._resolve_names(names)
        if isinstance(features, str):
            features = [features]

        # Fail early if plotting is requested but the embedding is missing.
        if plot:
            for nm in table_names:
                df = self.tables[nm]
                if plot_x not in df.columns or plot_y not in df.columns:
                    raise KeyError(
                        f"plot=True needs '{plot_x}'/'{plot_y}' in table "
                        f"'{nm}', but they are missing. Run "
                        f"reduce_dim(method='umap') before clustering, or set "
                        f"plot_x/plot_y to existing columns."
                    )

        for nm in table_names:
            df = self.tables[nm]

            missing = [f for f in features if f not in df.columns]
            if missing:
                if verbose:
                    print(f"\033[1mWarning:\033[0m '{nm}' missing features: "
                          f"{missing}. Skipped.")
                continue

            # Build matrix and drop rows with any NaN/Inf in features
            sub = df[features].replace([np.inf, -np.inf], np.nan).dropna()
            if len(sub) < 10:
                if verbose:
                    print(f"Skipping '{nm}': only {len(sub)} valid rows.")
                continue

            if nsamples is not None and len(sub) > nsamples:
                sub = sub.sample(n=nsamples, random_state=random_state)

            X = sub.values
            idx = sub.index

            probs = None
            soft = None
            if method == "evoc":
                clusterer = evoc.EVoC(
                    noise_level=noise_level,
                    base_min_cluster_size=base_min_cluster_size,
                    n_neighbors=n_neighbors,
                    min_samples=min_samples,
                    n_epochs=n_epochs,
                    node_embedding_dim=node_embedding_dim,
                    symmetrize_graph=symmetrize_graph,
                    random_state=random_state,
                )
                labels = clusterer.fit_predict(X)
                layers = list(clusterer.cluster_layers_)
            elif method == "hdbscan":
                if soft_clustering:
                    # soft clustering solo existe en el paquete `hdbscan`
                    # (sklearn.cluster.HDBSCAN no lo soporta) y necesita
                    # prediction_data=True.
                    try:
                        import hdbscan as _hdbscan
                    except ImportError as e:
                        raise ImportError(
                            "soft_clustering=True needs the 'hdbscan' package "
                            "(pip install hdbscan); sklearn's HDBSCAN can't "
                            "compute membership vectors."
                        ) from e
                    clusterer = _hdbscan.HDBSCAN(
                        min_cluster_size=int(base_min_cluster_size),
                        min_samples=int(min_samples) if min_samples else None,
                        cluster_selection_epsilon=cluster_selection_epsilon,
                        cluster_selection_method=cluster_selection_method,
                        metric=metric,
                        prediction_data=True,
                    )
                    labels = clusterer.fit_predict(X)
                    # matriz (n_filas × n_clusters) de pertenencia blanda
                    soft = _hdbscan.all_points_membership_vectors(clusterer)
                else:
                    clusterer = HDBSCAN(
                        min_cluster_size=int(base_min_cluster_size),
                        min_samples=int(min_samples) if min_samples else None,
                        cluster_selection_epsilon=cluster_selection_epsilon,
                        cluster_selection_method=cluster_selection_method,
                        metric=metric,
                    )
                    labels = clusterer.fit_predict(X)
                probs = clusterer.probabilities_      # confianza por punto [0,1]
                layers = []                           # HDBSCAN es plano (sin capas)
            elif method == "kmeans":
                clusterer = KMeans(
                    n_clusters=int(n_clusters),
                    random_state=random_state,
                    n_init=10,
                )
                labels = clusterer.fit_predict(X)     # sin ruido: todo asignado
                layers = []                           # KMeans es plano (sin capas)

            # Write labels back to the table
            label_col = f"cluster_{method}"
            df[label_col] = pd.Series(pd.NA, index=df.index, dtype="Int32")
            df.loc[idx, label_col] = pd.array(labels.astype("int32"),
                                              dtype="Int32")

            # Membership probability (HDBSCAN only) — continuous confidence
            if probs is not None:
                prob_col = f"cluster_{method}_prob"
                df[prob_col] = pd.Series(np.nan, index=df.index, dtype="float32")
                df.loc[idx, prob_col] = probs.astype("float32")

            for k, layer in enumerate(layers):
                layer_col = f"cluster_{method}_L{k}"
                df[layer_col] = pd.Series(pd.NA, index=df.index, dtype="Int32")
                df.loc[idx, layer_col] = pd.array(layer.astype("int32"),
                                                  dtype="Int32")

            if verbose:
                n_c = int(labels.max() + 1) if len(labels) else 0
                n_noise = int((labels == -1).sum())
                print(f"\n{nm}: {method.upper()} on {len(X):,} rows × "
                      f"{X.shape[1]} features")
                print(f"  Main clusters: {n_c} | noise: {n_noise:,} "
                      f"({n_noise/max(len(labels),1):.1%})")
                for k, layer in enumerate(layers):
                    print(f"  L{k}: {layer.max()+1} clusters")

            # Soft clustering → tabla nueva con el vector de pertenencia
            if soft is not None:
                soft_df = df.loc[idx].copy()
                n_soft = soft.shape[1]
                for j in range(n_soft):
                    soft_df[f"soft_c{j}"] = soft[:, j].astype("float32")
                soft_df["soft_label"] = soft.argmax(axis=1).astype("int32")
                soft_df["soft_prob"] = soft.max(axis=1).astype("float32")
                soft_name = f"{nm}_soft"
                self.tables[soft_name] = soft_df
                if verbose:
                    print(f"  Soft clustering → tabla '{soft_name}' "
                          f"({len(soft_df):,} filas × {n_soft} clusters): "
                          f"soft_c0…soft_c{n_soft-1}, soft_label, soft_prob")

            if plot:
                self._plot_cluster_layers(
                    nm, method, x=plot_x, y=plot_y, figsize=plot_figsize)

    def _plot_cluster_layers(self, nm, method, x="umap_0", y="umap_1",
                             figsize=None, s=2, alpha=0.3, annotate=True,
                             min_label_size=0):
        """Grid of (x, y) scatters, one panel per hierarchical layer L*.

        Each panel colours the points by that layer's cluster labels. Larger
        clusters are drawn with a lower z-order so smaller ones stay visible
        on top, and each cluster's number is annotated at its centroid.
        Raises KeyError if `x`/`y` are not present in table `nm`.

        Parameters
        ----------
        s, alpha : float
            Point size and opacity (kept small/low so dense clusters don't
            hide the rest).
        annotate : bool
            Draw each cluster's numeric label at its centroid.
        min_label_size : int
            Only annotate clusters with at least this many points (reduces
            clutter on layers with very many clusters).
        """
        df = self.tables[nm]
        if x not in df.columns or y not in df.columns:
            raise KeyError(
                f"Cannot plot: '{x}'/'{y}' not in table '{nm}'. "
                f"Run reduce_dim(method='umap') first."
            )

        # Hierarchical layer columns, ordered L0, L1, … (fall back to main).
        layer_cols = sorted(
            (c for c in df.columns if c.startswith(f"cluster_{method}_L")),
            key=lambda c: int(c.rsplit("_L", 1)[1]),
        )
        if not layer_cols:
            layer_cols = [f"cluster_{method}"]

        n = len(layer_cols)
        n_cols = min(3, n)
        n_rows = int(np.ceil(n / n_cols))
        if figsize is None:
            figsize = (6 * n_cols, 5 * n_rows)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize,
                                 squeeze=False)
        flat = axes.flatten()

        for ax, lc in zip(flat, layer_cols):
            sub = df[[x, y, lc]].replace([np.inf, -np.inf], np.nan).dropna()
            n_clusters = (int(sub[lc].max()) + 1) if len(sub) else 0

            # Skip labels entirely on layers with too many clusters.
            label_this = annotate and n_clusters <= 50

            # Clusters from largest to smallest → big ones get the LOWEST
            # z-order, so the small clusters are drawn on top and stay visible.
            counts = sub[lc].value_counts()
            for z, lab in enumerate(counts.index):
                pts = sub[sub[lc] == lab]
                lab = int(lab)
                # Noise (-1) is always grey.
                color = "gray" if lab == -1 else self._get_color(lab)
                ax.scatter(pts[x], pts[y], s=s, alpha=alpha, color=color,
                           zorder=z, linewidths=0)
                if (label_this and lab != -1
                        and len(pts) >= min_label_size):
                    ax.text(
                        pts[x].median(), pts[y].median(), str(lab),
                        fontsize=8, fontweight="bold", ha="center",
                        va="center", zorder=n_clusters + 10, color="black",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white",
                                  ec="none", alpha=0.6),
                    )

            ax.set_xlabel(x)
            ax.set_ylabel(y)
            ax.set_title(f"{lc} ({n_clusters} clusters)")

        for ax in flat[n:]:
            ax.axis("off")

        fig.suptitle(f"{nm}: {method.upper()} layers", fontsize=14)
        plt.tight_layout()
        plt.show()

    # ──────────────────────────────────────────────────────────────────────
    # Dimensionality reduction
    # ──────────────────────────────────────────────────────────────────────
    def reduce_dim(
        self,
        names,
        features,
        method="umap",
        nsamples=None,
        n_components=2,
        # UMAP params
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
        plot=False,
        plot_figsize=(8, 6),
        verbose=True,
        **umap_kwargs,
    ):
        """Project features to a low-dim embedding and add it as new columns.

        Columns added per table:
          - ``{method}_0``, ``{method}_1``, ... ``{method}_{n_components-1}``

        Parameters
        ----------
        names : str | list | "all"
            Table(s) to project. Each is reduced independently.
        features : list of str
            Columns used to build the feature matrix X.
        method : str
            Reduction algorithm. Currently only "umap".
        nsamples : int or None
            If given and a table has more rows, randomly subsample this many
            before fitting. Non-sampled rows get NaN in the embedding columns.
        n_components : int
            Dimensionality of the output embedding (2 = the usual umap_0/umap_1).
        n_neighbors, min_dist, metric, random_state :
            UMAP parameters (forwarded to umap.UMAP).
        **umap_kwargs :
            Any extra UMAP parameter, forwarded verbatim to umap.UMAP
            (e.g. ``n_jobs=-1``, ``low_memory=False``). Note the name is
            ``n_jobs`` (with underscore), not ``njobs``.
        plot : bool
            If True (and n_components ≥ 2), after projecting draw the embedding
            of each table in gray with selected (green) and tight (red) overlaid
            (when those membership columns exist).
        plot_figsize : (float, float)
            Figure size for the embedding plot.
        verbose : bool
        """
        valid_methods = {"umap"}
        if method not in valid_methods:
            raise ValueError(
                f"Unknown method '{method}'. Available: {valid_methods}."
            )

        if method == "umap":
            import umap

        table_names = self._resolve_names(names)
        if isinstance(features, str):
            features = [features]

        for nm in table_names:
            df = self.tables[nm]

            missing = [f for f in features if f not in df.columns]
            if missing:
                if verbose:
                    print(f"\033[1mWarning:\033[0m '{nm}' missing features: "
                          f"{missing}. Skipped.")
                continue

            sub = df[features].replace([np.inf, -np.inf], np.nan).dropna()
            if len(sub) < 10:
                if verbose:
                    print(f"Skipping '{nm}': only {len(sub)} valid rows.")
                continue

            if nsamples is not None and len(sub) > nsamples:
                sub = sub.sample(n=nsamples, random_state=random_state)

            X = sub.values
            idx = sub.index

            if method == "umap":
                reducer = umap.UMAP(
                    n_components=n_components,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    metric=metric,
                    random_state=random_state,
                    **umap_kwargs,
                )
                emb = reducer.fit_transform(X)

            for k in range(n_components):
                col = f"{method}_{k}"
                df[col] = pd.Series(np.nan, index=df.index, dtype="float32")
                df.loc[idx, col] = emb[:, k].astype("float32")

            if verbose:
                added = ", ".join(f"{method}_{k}" for k in range(n_components))
                print(f"\n{nm}: {method.upper()} on {len(X):,} rows × "
                      f"{X.shape[1]} features → {n_components}D")
                print(f"  Added columns: {added}")

            # Embedding plot: grouped (grey) + selected (green) + tight (red)
            if plot and n_components >= 2:
                ex, ey = f"{method}_0", f"{method}_1"
                fig, ax = plt.subplots(figsize=plot_figsize)
                self.plot_scatter(name=nm, x=ex, y=ey, color="gray",
                                  s=0.5, alpha=0.3, label=nm, ax=ax)
                if "in_selected" in df.columns:
                    self.plot_scatter(name=nm, query="in_selected == 1", x=ex, y=ey,
                                      color="green", s=1, alpha=0.5,
                                      label="selected", ax=ax)
                if "in_tight" in df.columns:
                    self.plot_scatter(name=nm, query="in_tight == 1", x=ex, y=ey,
                                      color="red", s=1, alpha=0.5,
                                      label="tight", ax=ax)
                ax.set_title(f"{nm}: {method.upper()} embedding")
                plt.tight_layout()
                plt.show()

    # ──────────────────────────────────────────────────────────────────────
    # Plotting
    # ──────────────────────────────────────────────────────────────────────
    def plot_distribution(
        self,
        name,                       # str | list | "all"
        x,                          # column name
        kind="hist",                # "hist" | "step" | "kde" | "violin"
        x_scale=None,
        y_scale=None,
        bins=50,                    # int | list[int]
        color=None,                 # str | list | None (auto from tab20+b+c)
        alpha=0.5,
        histtype="full",
        density=False,
        linewidth=1.5,
        label=None,
        xlabel=None,                # custom x-axis label (None → column name)
        ylabel=None,                # custom y-axis label (None → "count"/"density")
        ax=None,
        title=None,
        legend=True,
        dpi=100,
        save=None,
    ):
        """Plot distribution of column `x`. Supports multiple tables overlaid.

        Parameters
        ----------
        name : str or list or "all"
        x : str — column to plot.
        kind : {"hist", "step", "kde", "violin"}
        x_scale, y_scale : {"log", "symlog", None}
        bins, color, alpha, histtype, density, linewidth, label :
            Scalar (applied to all) or list (one per table).
        dpi : int
            Figure resolution (only used when a new figure is created).
        save : str or None
            Path to save the figure (e.g. "fig.png"). If None, not saved.
        """
        names = self._resolve_names(name)
        n = len(names)

        bins_l     = self._broadcast(bins, n)
        color_l    = self._broadcast(color, n)
        alpha_l    = self._broadcast(alpha, n)
        histtype_l = self._broadcast(histtype, n)
        density_l  = self._broadcast(density, n)
        lw_l       = self._broadcast(linewidth, n)
        label_l    = self._broadcast(label, n) if label is not None else list(names)

        for i in range(n):
            if color_l[i] is None:
                color_l[i] = self._get_color(i)

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5), dpi=dpi)
        else:
            fig = ax.figure

        all_data = pd.concat([
            self.tables[nm][x].replace([np.inf, -np.inf], np.nan).dropna()
            for nm in names
        ])
        if len(all_data) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes)
            return ax
        lo, hi = np.nanpercentile(all_data, [0.5, 99.5])

        # ─── Violin ──────────────────────────────────────────────────────
        if kind == "violin":
            data_list = [
                self.tables[nm][x].replace([np.inf, -np.inf], np.nan).dropna()
                for nm in names
            ]
            parts = ax.violinplot(data_list, positions=range(n), showmedians=True)
            for i, body in enumerate(parts["bodies"]):
                body.set_facecolor(color_l[i]); body.set_alpha(alpha_l[i])
            ax.set_xticks(range(n))
            ax.set_xticklabels(names, rotation=20)
            ax.set_ylabel(ylabel if ylabel is not None else x)
            if xlabel is not None:
                ax.set_xlabel(xlabel)
            self._apply_scale(ax, "y", x_scale)
            if title is not None:
                ax.set_title(title)
            plt.tight_layout()
            if save is not None:
                fig.savefig(save, dpi=dpi, bbox_inches="tight")
            return ax

        # ─── hist / step / kde ───────────────────────────────────────────
        for i, nm in enumerate(names):
            data = self.tables[nm][x].replace([np.inf, -np.inf], np.nan).dropna()
            if len(data) < 2:
                continue

            if kind in ("hist", "step"):
                if x_scale == "log" and lo > 0:
                    bin_edges = np.logspace(np.log10(lo), np.log10(hi), bins_l[i] + 1)
                else:
                    bin_edges = np.linspace(lo, hi, bins_l[i] + 1)
                ht = "step" if kind == "step" else histtype_l[i]
                ax.hist(data, bins=bin_edges, color=color_l[i],
                        alpha=alpha_l[i], histtype=ht,
                        density=density_l[i], label=label_l[i],
                        linewidth=lw_l[i])

            elif kind == "kde":
                try:
                    sns.kdeplot(data, ax=ax, color=color_l[i], alpha=alpha_l[i],
                                label=label_l[i], linewidth=lw_l[i],
                                log_scale=(x_scale == "log"))
                except Exception:
                    pass
            else:
                raise ValueError(
                    f"Unknown kind '{kind}'. Use 'hist', 'step', 'kde' or 'violin'."
                )

        if kind != "kde":
            self._apply_scale(ax, "x", x_scale)
        elif x_scale == "symlog":
            ax.set_xscale("symlog", linthresh=1)
        self._apply_scale(ax, "y", y_scale)

        ax.set_xlim(lo, hi)
        ax.set_xlabel(xlabel if xlabel is not None else x)
        default_ylabel = "density" if (any(density_l) or kind == "kde") else "count"
        ax.set_ylabel(ylabel if ylabel is not None else default_ylabel)
        if title is not None:
            ax.set_title(title)
        if legend:
            ax.legend(fontsize=9)
        plt.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=dpi, bbox_inches="tight")
        return ax

    def plot_scatter(
        self,
        name,
        x, y,
        x_scale=None, y_scale=None,
        s=2,                          # scalar | list per table | column name
        size_range=(2, 50),           # (smin, smax) when s is a column name
        size_log=False,               # log-transform values before mapping size
        xlim=None,                    # (lo, hi) or None
        ylim=None,                    # (lo, hi) or None
        xlabel=None,                  # custom x-axis label (None → column name)
        ylabel=None,                  # custom y-axis label (None → column name)
        alpha=0.3,                    # FILL alpha
        edge_alpha=None,              # EDGE alpha (None → same as alpha)
        linewidth=0,                  # edge thickness (0 = no visible edge)
        edge_color=None,              # edge color (None → same as fill color)
        color=None,                   # solid color, OR a column name → color by it
        cmap="viridis",               # colormap used when `color` is a column name
        marker="o",
        label=None,
        zorder=None,                  # scalar or list per series (higher = drawn on top)
        density_alpha=None,           # alpha for KDE isolines (scalar or list per series)
        query=None,                   # pandas query string to filter rows before plotting
        group_by=None,                # split each table by unique values of this column
        group_values=None,            # optional subset of group values to show
        density=None,                 # None | "hexbin" | "hist2d" | "kde" | "combo"
        density_cmap="viridis",
        density_gridsize=50,          # hexbin/hist2d resolution
        density_log=False,            # log-scale color (counts)
        density_levels=8,             # number of KDE contours
        show_points=None,             # None → auto: True for "kde"/"combo", False for hexbin/hist2d
        ax=None,
        title=None,
        legend=True,
        grid=False,
        dpi=100,
        save=None,
    ):
        """Scatter plot of `x` vs `y`. Supports multiple tables overlaid.

        Parameters
        ----------
        name : str or list or "all"
        x, y : str
        x_scale, y_scale : {"log", "symlog", None}
        s : scalar, list per table, or str (column name)
            If a string, marker sizes are mapped from that column's values
            (normalised globally across all listed tables).
        size_range : (float, float)
            Min/max marker size in points² when s is a column name.
        size_log : bool
            If True and s is a column name, log10-transform values before
            mapping to size.
        xlim, ylim : (lo, hi) tuples or None
            Set axis limits explicitly.
        alpha, color, marker, label : scalar or list per series.
            With group_by, "series" = (table, group value). Without it,
            "series" = table. List inputs must match the total series count.
            If ``color`` is a **column name**, points are coloured by that
            column's values with ``cmap`` and a colorbar (vmin/vmax = 1–99
            percentile pooled across the listed tables).
        cmap : str
            Colormap used when ``color`` is a column name.
        zorder : scalar, list per series, or None
            Drawing order on the z-axis. Higher = drawn on top. Applied to
            both scatter points and KDE contours. None (default) keeps
            matplotlib's natural order (later series end up on top).
        density_alpha : scalar, list per series, or None
            Opacity for KDE isolines, independent from ``alpha`` (which
            applies to scatter points). None = full opacity. For
            ``density="combo"`` the first value is used for the pooled
            white contour.
        query : str or None
            pandas query string applied to every listed table before plotting
            (rows, density and size mapping all use the filtered subset).
            Example: ``query="in_tight == 1"`` to keep only rows that are in
            the tight table. For column names with dots/spaces use backticks,
            e.g. ``query="`kep.0.fmass` > 0.5"``.
        group_by : str or None
            Column name. If given, each table is split by the unique non-null
            values of this column; each subset becomes its own series (own
            colour, own KDE contour, own legend entry). Typical use:
            ``group_by="cluster_evoc"`` to colour clusters. Combine with
            ``query`` to filter first, then split.
        group_values : list or None
            Optional subset of values from ``group_by`` to keep. If None,
            all unique values are shown (sorted; ``-1`` rendered last).
        """
        names = self._resolve_names(name)

        # Optional row filter applied to every listed table before plotting.
        if query is not None:
            tables = {nm: self.tables[nm].query(query) for nm in names}
        else:
            tables = {nm: self.tables[nm] for nm in names}

        # Detect if s is a column name (size mapping)
        size_by = s if isinstance(s, str) else None

        # Detect if `color` is a column name → color each point by that variable
        color_by = (color if isinstance(color, str)
                    and color in tables[names[0]].columns else None)
        if color_by is not None:
            color = None          # not a solid color; values drive the colormap
            _cv = pd.concat([
                tables[nm][color_by].replace([np.inf, -np.inf], np.nan).dropna()
                for nm in names
            ])
            cvmin, cvmax = (np.nanpercentile(_cv.values, [1, 99])
                            if len(_cv) else (None, None))

        # Build the list of "series". Without group_by, one series per listed
        # table. With group_by, one series per (table, unique value) pair —
        # each gets its own colour, KDE contour, scatter, and legend entry.
        if group_by is None:
            series = [{"label": nm, "source": tables[nm]} for nm in names]
        else:
            series = []
            for nm in names:
                t = tables[nm]
                if group_by not in t.columns:
                    raise KeyError(
                        f"group_by column '{group_by}' not in table '{nm}'."
                    )
                col = t[group_by]
                if group_values is not None:
                    # Respect user-provided order. Skip values not present
                    # in the column (silently).
                    present = set(col.dropna().unique().tolist())
                    uniques = [v for v in group_values if v in present]
                else:
                    uniques = col.dropna().unique().tolist()
                    try:
                        uniques = sorted(uniques, key=lambda v: (int(v) == -1, int(v)))
                    except (TypeError, ValueError):
                        uniques = sorted(uniques, key=str)
                for v in uniques:
                    sub = t.loc[col == v]
                    disp = (f"{nm}:{group_by}={v}" if len(names) > 1
                            else f"{group_by}={v}")
                    series.append({"label": disp, "source": sub})
            if not series:
                raise ValueError(
                    f"group_by='{group_by}' yielded no series — check the column "
                    f"and group_values."
                )
        n = len(series)

        s_l          = self._broadcast(s, n) if size_by is None else None
        alpha_l      = self._broadcast(alpha, n)
        edge_alpha_l = self._broadcast(edge_alpha, n)
        lw_l         = self._broadcast(linewidth, n)
        edge_color_l = self._broadcast(edge_color, n)
        color_l      = self._broadcast(color, n)
        marker_l     = self._broadcast(marker, n)
        zorder_l     = self._broadcast(zorder, n)
        density_alpha_l = self._broadcast(density_alpha, n)
        label_l      = (self._broadcast(label, n) if label is not None
                        else [item["label"] for item in series])

        for i in range(n):
            if color_l[i] is None:
                color_l[i] = self._get_color(i)

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=dpi)
        else:
            fig = ax.figure

        # Global size normalisation (only if s is a column name)
        size_to_pts = None
        if size_by is not None:
            for item in series:
                if size_by not in item["source"].columns:
                    raise KeyError(
                        f"Column '{size_by}' not in series '{item['label']}'."
                    )
            all_vals = pd.concat([
                item["source"][size_by].replace([np.inf, -np.inf], np.nan).dropna()
                for item in series
            ])
            if size_log:
                pos = all_vals[all_vals > 0]
                if len(pos) == 0:
                    raise ValueError(
                        f"s='{size_by}' has no positive values; cannot use size_log=True."
                    )
                vmin, vmax = np.log10(pos).quantile([0.01, 0.99])
            else:
                vmin, vmax = all_vals.quantile([0.01, 0.99])
            if vmax == vmin:
                vmax = vmin + 1.0
            smin, smax = size_range

            def size_to_pts(values):
                v = values.astype(float)
                if size_log:
                    v = np.where(v > 0, np.log10(v), np.nan)
                v_norm = (v - vmin) / (vmax - vmin)
                v_norm = np.clip(v_norm, 0, 1)
                v_norm = np.nan_to_num(v_norm, nan=0.0)
                return smin + v_norm * (smax - smin)

        # ── Density layer (background, pooled across all listed tables) ──
        if density is not None:
            valid_density = {"hexbin", "hist2d", "kde", "combo"}
            if density not in valid_density:
                raise ValueError(
                    f"Unknown density='{density}'. Use one of {valid_density}."
                )
            pooled = pd.concat([
                tables[nm][[x, y]]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                for nm in names
            ], ignore_index=True)

            if len(pooled) >= 10:
                xs, ys = pooled[x].values, pooled[y].values

                if density in ("hexbin", "combo"):
                    hb = ax.hexbin(
                        xs, ys,
                        gridsize=density_gridsize,
                        cmap=density_cmap,
                        xscale="log" if x_scale == "log" else "linear",
                        yscale="log" if y_scale == "log" else "linear",
                        bins="log" if density_log else None,
                        mincnt=1,
                    )
                    fig.colorbar(hb, ax=ax,
                                 label="count (log)" if density_log else "count")

                elif density == "hist2d":
                    ax.hist2d(
                        xs, ys,
                        bins=density_gridsize,
                        cmap=density_cmap,
                        norm=mcolors.LogNorm() if density_log else None,
                    )

                if density in ("kde", "combo"):
                    # Manual KDE → labelled containment contours
                    try:
                        from scipy.stats import gaussian_kde

                        # Helper: compute and plot one KDE set
                        def _draw_kde_contours(xs_input, ys_input, line_color,
                                               legend_label=None, zorder=None,
                                               alpha=None):
                            xs_k = np.log10(xs_input) if x_scale == "log" else xs_input
                            ys_k = np.log10(ys_input) if y_scale == "log" else ys_input
                            mask_finite = np.isfinite(xs_k) & np.isfinite(ys_k)
                            xs_k = xs_k[mask_finite]
                            ys_k = ys_k[mask_finite]
                            if len(xs_k) < 20:
                                return
                            if len(xs_k) > 50_000:
                                rng = np.random.default_rng(42)
                                idx = rng.choice(len(xs_k), 50_000, replace=False)
                                xs_k = xs_k[idx]
                                ys_k = ys_k[idx]

                            kde = gaussian_kde(np.vstack([xs_k, ys_k]))
                            xi = np.linspace(xs_k.min(), xs_k.max(), 150)
                            yi = np.linspace(ys_k.min(), ys_k.max(), 150)
                            X, Y = np.meshgrid(xi, yi)
                            Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)

                            if isinstance(density_levels, (list, tuple)):
                                fractions = sorted(density_levels)
                            else:
                                k = int(density_levels)
                                fractions = list(np.linspace(0.1, 0.95, k))

                            Z_sorted = np.sort(Z.ravel())[::-1]
                            cumsum = np.cumsum(Z_sorted) / Z_sorted.sum()
                            level_for = {}
                            for q in fractions:
                                idx_ = np.searchsorted(cumsum, q)
                                if 0 < idx_ < len(Z_sorted):
                                    level_for[q] = Z_sorted[idx_]
                            if not level_for:
                                return

                            items = sorted(level_for.items(), key=lambda kv: kv[1])
                            levels = [lvl for _, lvl in items]
                            fracs  = [q for q, _ in items]

                            X_plot = 10**X if x_scale == "log" else X
                            Y_plot = 10**Y if y_scale == "log" else Y

                            contour_kw = {}
                            if zorder is not None:
                                contour_kw["zorder"] = zorder
                            if alpha is not None:
                                contour_kw["alpha"] = alpha
                            cs = ax.contour(X_plot, Y_plot, Z,
                                            levels=levels,
                                            colors=[line_color]*len(levels),
                                            linewidths=1.2,
                                            **contour_kw)
                            fmt = {lvl: f"{q*100:.0f}%"
                                   for lvl, q in zip(levels, fracs)}
                            ax.clabel(cs, inline=True, fontsize=8, fmt=fmt)

                            if legend_label is not None:
                                plot_kw = {} if alpha is None else {"alpha": alpha}
                                ax.plot([], [], color=line_color,
                                        label=legend_label, **plot_kw)

                        if density == "combo":
                            # Pooled contours over hexbin (single white set)
                            _draw_kde_contours(xs, ys, line_color="white",
                                               alpha=density_alpha_l[0])
                        else:  # density == "kde"
                            # If the scatter points will also be drawn, they
                            # carry the legend entry — so the contour skips it
                            # (avoids a duplicate line+point per series).
                            _pts_shown = (show_points if show_points is not None
                                          else (density is None or density == "kde"))
                            # One contour set per series, each with its colour
                            for i, item in enumerate(series):
                                sub = (item["source"][[x, y]]
                                       .replace([np.inf, -np.inf], np.nan)
                                       .dropna())
                                if len(sub) == 0:
                                    continue
                                c_line = color_l[i] if color_l[i] is not None else "black"
                                _draw_kde_contours(
                                    sub[x].values, sub[y].values,
                                    line_color=c_line,
                                    legend_label=(None if _pts_shown
                                                  else f"{label_l[i]} ({len(sub):,})"),
                                    zorder=zorder_l[i],
                                    alpha=density_alpha_l[i],
                                )
                    except Exception:
                        pass

        # Decide if we should still show scatter points
        if show_points is None:
            # No points for hexbin/hist2d/combo; points only for plain "kde" or no density
            show_points = density is None or density == "kde"

        scatter_series = series if show_points else []

        color_mappable = None    # holds the PathCollection for the colorbar
        for i, item in enumerate(scatter_series):
            cols_needed = ([x, y] + ([size_by] if size_by is not None else [])
                           + ([color_by] if color_by is not None else []))
            df = (item["source"][cols_needed]
                  .replace([np.inf, -np.inf], np.nan)
                  .dropna())
            if len(df) == 0:
                continue
            sizes = size_to_pts(df[size_by].values) if size_by is not None else s_l[i]
            scatter_kw = {} if zorder_l[i] is None else {"zorder": zorder_l[i]}

            if color_by is not None:
                # Color each point by the column's value (continuous colormap)
                color_mappable = ax.scatter(
                    df[x], df[y], s=sizes, c=df[color_by].values,
                    cmap=cmap, vmin=cvmin, vmax=cvmax,
                    alpha=alpha_l[i], linewidths=lw_l[i], marker=marker_l[i],
                    label=f"{label_l[i]} ({len(df):,})", **scatter_kw)
            else:
                # Compose face/edge colors with possibly different alphas
                face_rgba = mcolors.to_rgba(color_l[i], alpha=alpha_l[i])
                edge_c = edge_color_l[i] if edge_color_l[i] is not None else color_l[i]
                ea = edge_alpha_l[i] if edge_alpha_l[i] is not None else alpha_l[i]
                edge_rgba = mcolors.to_rgba(edge_c, alpha=ea)
                ax.scatter(df[x], df[y],
                           s=sizes,
                           facecolors=[face_rgba],
                           edgecolors=[edge_rgba],
                           linewidths=lw_l[i],
                           marker=marker_l[i],
                           label=f"{label_l[i]} ({len(df):,})",
                           **scatter_kw)

        if color_mappable is not None:
            fig.colorbar(color_mappable, ax=ax, label=color_by)

        self._apply_scale(ax, "x", x_scale)
        self._apply_scale(ax, "y", y_scale)
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel if xlabel is not None else x)
        ax.set_ylabel(ylabel if ylabel is not None else y)
        if title is not None:
            ax.set_title(title)
        if grid:
            ax.grid(True, alpha=0.3)
        if legend:
            leg_title = f"size: {size_by}" if size_by is not None else None
            ax.legend(markerscale=3, fontsize=8, loc="best", title=leg_title)
        plt.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=dpi, bbox_inches="tight")
        return ax
