#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Positive-unlabeled bagging with anchored negatives.

    Setting. A few hundred confirmed real orbits (P), a few tens of confirmed spurious solutions (N)
    and a large unlabeled sample (U) that is a mixture of both. Standard PU bagging (Mordelet &
    Vert 2014) trains many classifiers of P against random draws of U and averages the out-of-bag
    predictions, so that every source is scored only by models that never saw it. The twist here is
    that the confirmed negatives are ANCHORED into every bag. Dumped into U they are diluted away
    (tens among hundreds of thousands); anchored, they compete with the ~|P| random "negatives" of
    each bag and teach the classifier the one spurious mode that no quality flag sees, the
    long-period companion fitted as a short-period alias.

    Validation is done on held-out labels of BOTH classes (cv_positives, cv_negatives) and the
    calibration from bagged score to p_real is fitted on those held-out scores only, so nothing in
    the reported numbers is circular.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold


# ------------------------------------------------------------------------------------------------
# Model families
# ------------------------------------------------------------------------------------------------
def make_families(X, mono=None, names=("lgbm", "xgb", "hgb", "extratrees"), n_jobs=-1, random_state=0):
    """Build the ensemble of model families trained in every bag.

    Each family is a tuple (name, factory, X_family). Gradient-boosting families handle NaN natively
    and read ``X``; ExtraTrees needs a median-imputed copy. Families whose library is not installed
    are skipped silently (lightgbm and xgboost are optional), the sklearn ones are always available.

    Parameters
    ----------
    X : DataFrame
        Feature frame (see features.feature_matrix).
    mono : list of int or None
        Monotonic constraints aligned with the columns of X (+1, -1 or 0). Never constrain a feature
        whose good value is central (a reduced chi-square close to 1), it is not monotonic.
    names : iterable of str
        Families to include, among 'lgbm', 'xgb', 'hgb', 'extratrees'.
    random_state : int
        Seed of the learners, so that a run is reproducible (the bag draws use seed0 + bag).
    """
    mono = list(mono) if mono is not None and any(mono) else None
    X_imp = X.fillna(X.median())
    families = []
    for name in names:
        if name == "lgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError:
                continue
            families.append((name, lambda: LGBMClassifier(
                n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=30, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, monotone_constraints=mono,
                n_jobs=n_jobs, verbosity=-1, random_state=random_state), X))
        elif name == "xgb":
            try:
                from xgboost import XGBClassifier
            except ImportError:
                continue
            families.append((name, lambda: XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=5.0, tree_method="hist", eval_metric="logloss",
                monotone_constraints=tuple(mono) if mono else None, n_jobs=n_jobs, verbosity=0,
                random_state=random_state), X))
        elif name == "hgb":
            families.append((name, lambda: HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_depth=4, l2_regularization=5.0, monotonic_cst=mono,
                random_state=random_state), X))
        elif name == "extratrees":
            families.append((name, lambda: ExtraTreesClassifier(
                n_estimators=200, min_samples_leaf=5, n_jobs=n_jobs, class_weight="balanced",
                random_state=random_state), X_imp))
        else:
            raise ValueError(f"unknown family '{name}'")
    if not families:
        raise ImportError("no model family available")
    return families


# ------------------------------------------------------------------------------------------------
# Bagging
# ------------------------------------------------------------------------------------------------
def run_pu_bagging(families, P_idx, U_idx, predict_idx, N_anchor=None, n_bags=50, neg_ratio=1.0, seed0=0,
                   verbose=False):
    """Out-of-bag PU bagging with anchored negatives and a model ensemble.

    Every bag trains each family on P (label 1) against N_anchor plus ``neg_ratio * |P|`` sources
    drawn from U with replacement (label 0), averages the family probabilities, and accumulates the
    prediction on the rows of ``predict_idx`` that were not in the bag.

    Returns
    -------
    s, c : arrays of length len(X)
        Sum of out-of-bag predictions and number of bags in which each row was out of bag. The
        score is s / c (see bagged_score). Rows of N_anchor are trained in every bag, so they have
        no production score; their clean scores come from cv_negatives.
    """
    n = len(families[0][2])
    s, c = np.zeros(n), np.zeros(n)
    P_idx = np.asarray(P_idx)
    neg_size = int(len(P_idx) * neg_ratio)
    N_anchor = np.array([], int) if N_anchor is None else np.asarray(N_anchor)
    predict_idx = np.asarray(predict_idx)
    for b in range(n_bags):
        rng = np.random.RandomState(seed0 + b)
        samp = rng.choice(U_idx, size=neg_size, replace=True)
        neg = np.concatenate([N_anchor, samp])
        tr = np.concatenate([P_idx, neg])
        ytr = np.r_[np.ones(len(P_idx)), np.zeros(len(neg))]
        oob = np.setdiff1d(predict_idx, np.concatenate([samp, N_anchor]))
        if not len(oob):
            continue
        preds = np.zeros(len(oob))
        for _name, make, Xm in families:
            clf = make().fit(Xm.iloc[tr], ytr)
            preds += clf.predict_proba(Xm.iloc[oob])[:, 1]
        preds /= len(families)
        s[oob] += preds
        c[oob] += 1
        if verbose and (b + 1) % 10 == 0:
            print(f"  bag {b + 1}/{n_bags}")
    return s, c


def bagged_score(s, c):
    """Average out-of-bag score, NaN where a row was never out of bag."""
    out = np.full(len(s), np.nan)
    m = c > 0
    out[m] = s[m] / c[m]
    return out


def score_unlabeled(families, P_idx, U_idx, N_idx=None, n_bags=100, seed0=0, verbose=False):
    """Production score of the unlabeled rows (P against U with the negatives anchored)."""
    s, c = run_pu_bagging(families, P_idx, U_idx, predict_idx=U_idx, N_anchor=N_idx, n_bags=n_bags,
                          seed0=seed0, verbose=verbose)
    return bagged_score(s, c)


# ------------------------------------------------------------------------------------------------
# Held-out validation
# ------------------------------------------------------------------------------------------------
def cv_positives(families, P_idx, U_idx, N_idx=None, k=5, n_bags=25, seed=0, n_eval=50_000):
    """Held-out scores of the positives, rotating which positives are hidden from training.

    For each fold the hidden positives and a fixed random subset of U (``n_eval`` rows) are scored,
    which gives the positive-vs-background AUROC. Returns a dict with 'held' (scores of the hidden
    positives, in the order of P_idx after the fold permutation), 'held_idx' (their row indices),
    'auroc' and 'auroc_std'.
    """
    P_idx = np.asarray(P_idx)
    kf = KFold(k, shuffle=True, random_state=seed)
    U_eval = np.random.RandomState(seed).choice(U_idx, min(n_eval, len(U_idx)), replace=False)
    held, held_idx, aucs = [], [], []
    for tr_p, te_p in kf.split(P_idx):
        s, c = run_pu_bagging(families, P_idx[tr_p], U_idx, np.concatenate([P_idx[te_p], U_eval]),
                              N_anchor=N_idx, n_bags=n_bags, seed0=seed)
        sc = bagged_score(s, c)
        held.extend(sc[P_idx[te_p]])
        held_idx.extend(P_idx[te_p])
        aucs.append(roc_auc_score(np.r_[np.ones(len(te_p)), np.zeros(len(U_eval))],
                                 np.r_[sc[P_idx[te_p]], sc[U_eval]]))
    return {"held": np.array(held), "held_idx": np.array(held_idx), "auroc": float(np.mean(aucs)),
            "auroc_std": float(np.std(aucs))}


def cv_negatives(families, P_idx, U_idx, N_idx, k=5, n_bags=25, seed=0):
    """Held-out scores of the anchored negatives (anchor k-1 folds, score the unseen fold).

    This is the proof that training on the alias mode generalises to unseen drifts. Returns a dict
    with 'held' and 'held_idx'.
    """
    N_idx = np.asarray(N_idx)
    kf = KFold(k, shuffle=True, random_state=seed)
    held, held_idx = [], []
    for tr_n, te_n in kf.split(N_idx):
        s, c = run_pu_bagging(families, P_idx, U_idx, N_idx[te_n], N_anchor=N_idx[tr_n], n_bags=n_bags, seed0=seed)
        sc = bagged_score(s, c)
        held.extend(sc[N_idx[te_n]])
        held_idx.extend(N_idx[te_n])
    return {"held": np.array(held), "held_idx": np.array(held_idx)}


def score_one(families, i, P_idx, U_idx, N_idx=None, n_bags=100, seed0=0):
    """Leave-one-out score of a single row (a positive is removed from P before training)."""
    P_idx = np.asarray(P_idx)
    s, c = run_pu_bagging(families, P_idx[P_idx != i], U_idx, np.array([i]), N_anchor=N_idx, n_bags=n_bags,
                          seed0=seed0)
    return float(bagged_score(s, c)[i])


# ------------------------------------------------------------------------------------------------
# Calibration and operating point
# ------------------------------------------------------------------------------------------------
def fit_calibration(held_pos, held_neg):
    """Platt (sigmoid) map from bagged score to p_real, fitted on the held-out labels only.

    The reference is roughly balanced, not the true class prior, so p_real is a relative probability,
    not an absolute occurrence rate.
    """
    x = np.r_[held_pos, held_neg]
    y = np.r_[np.ones(len(held_pos)), np.zeros(len(held_neg))]
    ok = np.isfinite(x)
    return LogisticRegression().fit(x[ok].reshape(-1, 1), y[ok])


def apply_calibration(cal, x):
    """p_real for an array of bagged scores (NaN stays NaN)."""
    x = np.asarray(x, dtype="float64")
    out = np.full(x.shape, np.nan)
    m = np.isfinite(x)
    if m.any():
        out[m] = cal.predict_proba(x[m].reshape(-1, 1))[:, 1]
    return out


def honest_calibration(held_pos, held_neg, k=5, seed=0):
    """Out-of-fold p_real of the held-out labels, so the reported medians are not circular.

    Returns (p_pos, p_neg) arrays.
    """
    x = np.r_[held_pos, held_neg]
    y = np.r_[np.ones(len(held_pos)), np.zeros(len(held_neg))]
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    oos = np.full(len(x), np.nan)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(x, y):
        oos[te] = apply_calibration(fit_calibration(x[tr][y[tr] == 1], x[tr][y[tr] == 0]), x[te])
    return oos[y == 1], oos[y == 0]


def completeness_contamination(p_pos, p_neg, thresholds=None):
    """Completeness (fraction of positives kept) and contamination (fraction of negatives kept) per threshold.

    The operating point is chosen on this curve, never on feature scatters. Returns a DataFrame.
    """
    thresholds = np.linspace(0, 1, 101) if thresholds is None else np.asarray(thresholds)
    p_pos = np.asarray(p_pos)[np.isfinite(p_pos)]
    p_neg = np.asarray(p_neg)[np.isfinite(p_neg)]
    rows = [(t, (p_pos > t).mean(), (p_neg > t).mean(), int((p_pos > t).sum()), int((p_neg > t).sum()))
            for t in thresholds]
    return pd.DataFrame(rows, columns=["threshold", "completeness", "contamination", "n_pos_kept", "n_neg_kept"])


# ------------------------------------------------------------------------------------------------
# Interpretation
# ------------------------------------------------------------------------------------------------
def fit_single(family, P_idx, U_idx, N_idx=None, seed=0):
    """Fit one model of a family on P against (N anchored + |P| random U), for SHAP or importances."""
    name, make, Xm = family
    rng = np.random.RandomState(seed)
    N_idx = np.array([], int) if N_idx is None else np.asarray(N_idx)
    neg = np.concatenate([N_idx, rng.choice(U_idx, size=len(P_idx), replace=False)])
    tr = np.concatenate([P_idx, neg])
    ytr = np.r_[np.ones(len(P_idx)), np.zeros(len(neg))]
    return make().fit(Xm.iloc[tr], ytr)


def shap_values(clf, X, idx=None, n_max=100_000, seed=0):
    """SHAP values of a fitted tree model on (a sample of) the rows ``idx``. Needs the shap package."""
    import shap
    idx = np.arange(len(X)) if idx is None else np.asarray(idx)
    if len(idx) > n_max:
        idx = np.random.RandomState(seed).choice(idx, n_max, replace=False)
    Xs = X.iloc[idx]
    sv = shap.TreeExplainer(clf).shap_values(Xs)
    sv = sv[1] if isinstance(sv, list) else sv
    return sv, Xs
