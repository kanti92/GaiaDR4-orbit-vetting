#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Calibrated supervised orbit-reality score (the interpretable baseline).

    Shared feature and label backbone for a per-source P_real = P(real orbit | features), trained on
    the full candidate table ("grouped", which spans the whole dynamic range of the features) and
    applied to the delivered selection ("selected"). Two label sources plug into the same modelling layer:

      * cross_domain_self_labels   Gaia-only. The astrometric domain (third-harmonic frequency shift,
                                   physical cut) and the image domain (SEA power ratio, IPD harmonic
                                   amplitude) are independent measurements of the same partial-
                                   resolution cause, so their AGREEMENT is a non-circular label.
      * rv_labels                  Gaia + radial-velocity anchors. A scan-angle artefact cannot fake
                                   a coherent RV orbit, so a period-matched companion is real and a
                                   drift / short-period mismatch is spurious.

    Model-aware: the K1 families (one Keplerian, with or without acceleration terms) share one feature
    footprint, the K2 family adds the features of the second companion. The pipeline is impute
    (median + missing indicator) -> quantile-normal transform (heavy tails) -> class-balanced logistic
    regression or LDA -> isotonic calibration. This is the ORBIT-REALITY axis only; the reliability of
    the mass for double-lined or eclipsing systems is a separate axis, not scored here.

    Paths. Nothing is hard-coded, call ``configure`` (or set the environment variable GAIAVET_ROOT)
    before loading any table. The expected layout is
        <root>/<merged>/<filt>/COMBINED_best_<model>_<filt>.parquet      per-model best-fit tables
        <root>/<astrom>                                                  all-source astrometry (image features)
        <root>/<known_systems>/<file>.parquet                            RV anchor catalogues (see ANCHOR_FILES)
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("GAIAVET_ROOT", "."))
MG = ROOT / "merged"
ASTROM = ROOT / "all_source_astrometry.parquet"
KS = ROOT / "known_systems"
MODS = ["K1A0", "K1A2", "K1A3", "K2A0"]
DNU_H3_CUT = 3.0 / (30 * 66)            # ~1.5152e-3 /d, the physical third-harmonic cut applied in `selected`

# RV anchor catalogues (file names inside KS), by role. Adapt to your own curated catalogues.
ANCHOR_FILES = {
    "binary": ["rv_binaries.parquet"],              # Keplerian RV binaries with a period column
    "planet": ["rv_planets.parquet"],               # RV planet hosts with a period column
    "drift":  ["rv_drifts.parquet"],                # long-period drifts (any short-period orbit is spurious)
    "flat":   ["rv_flat.parquet"],                  # flat RV stars (any orbit is spurious)
}


def configure(root, merged="merged", astrom="all_source_astrometry.parquet", known_systems="known_systems",
              anchor_files=None):
    """Set the location of the tables. ``anchor_files`` is a dict like ANCHOR_FILES."""
    global ROOT, MG, ASTROM, KS
    ROOT = Path(root)
    MG = ROOT / merged
    ASTROM = ROOT / astrom
    KS = ROOT / known_systems
    if anchor_files is not None:
        ANCHOR_FILES.update(anchor_files)

# --- feature groups (orbit-reality mechanism features) -------------------------------------
H3_K0   = ['kep.0.dnuH3Best', 'kep.0.snr_dnuH3Best', 'kep.0.dasH3Best', 'kep.0.snr_dasH3Best',
           'amp3th', 'snr_amp3th', 'DBIC_K1H[!0]', 'DBIC_K2H[!0]']          # astrometric H3/H5 family
H3_K1   = ['kep.1.dnuH3Best', 'kep.1.snr_dnuH3Best', 'kep.1.dasH3Best', 'kep.1.snr_dasH3Best',
           'kep.1.snr_as', 'perio.1.log10fap']                              # 2nd companion (K2A0 only)
IPDSEA  = ['ipd_gof_harmonic_amplitude', 'ipd_frac_high_gof', 'sea_power_ratio',
           'sea_power_fraction', 'sea_max_gap', 'sea_num_transits', 'sea_num_components']  # image domain
FITQ    = ['F2', 'DBIC_K0', 'perio.0.log10fap', 'nmaxres']
REGIME  = ['lin.snr_plx', 'kep.0.snr_as', 'kep.0.P']

def features_for(model):
    cols = H3_K0 + FITQ + REGIME + IPDSEA
    if model == 'K2A0':
        cols = cols + H3_K1
    return cols

# --- IO --------------------------------------------------------------------------------------
def _read_indexed(path, cols=None):
    d = pd.read_parquet(path, columns=cols, dtype_backend='pyarrow')
    d['source_id'] = pd.to_numeric(d['source_id'], errors='coerce')
    d = d.dropna(subset=['source_id']); d['source_id'] = d['source_id'].astype('int64')
    return d.drop_duplicates('source_id').set_index('source_id')

def _ipdsea():
    a = _read_indexed(ASTROM, cols=['source_id'] + IPDSEA)
    return a

def load_model(filt, model, with_ipdsea=True):
    """Merged best-model file for (filt, model), indexed by int64 source_id, IPD/SEA joined."""
    suf = '_grouped' if filt == 'grouped' else f'_{filt}'
    d = _read_indexed(MG / filt / f'COMBINED_best_{model}{suf}.parquet')
    if with_ipdsea:
        a = _ipdsea()
        for c in IPDSEA:
            d[c] = pd.to_numeric(a[c].reindex(d.index), errors='coerce').astype('float64')
    d['__model'] = model
    return d

def feature_matrix(d, model):
    """Numpy-float feature matrix for `model` (columns present only)."""
    cols = [c for c in features_for(model) if c in d.columns]
    X = d[cols].apply(pd.to_numeric, errors='coerce').astype('float64')
    return X.replace([np.inf, -np.inf], np.nan)   # ±inf (e.g. snr with zero err) → NaN for the imputer

# --- LABELS: Gaia-only (cross-domain self-labels) -------------------------------------------
def cross_domain_self_labels(d, image_q=0.66, snr_as_min=1.0):
    """Cross-domain self-labels (intra-Gaia orthogonality; module docstring). NOT circular: the
    astrometric domain (`dnuH3Best`, via the PHYSICAL cut 3/(30·66)) and the image domain
    (`sea_power_ratio`, `ipd_gof_harmonic_amplitude` fallback) are independent pipelines. Returns a
    Series in {+1 real, -1 spurious, NaN unlabeled}:
        spurious (-1): astrometric flag (dnuH3Best > cut) AND image flag (top `image_q` of SEA/IPD);
        real     (+1): astrometric clean (dnuH3Best ≤ cut) AND image clean (bottom `1-image_q`) AND
                       detectable (snr_as > min);
        unlabeled    : disagreements (the hard middle → left to the classifier / RV).
    NOTE: the spurious labels require dnuH3Best > cut, which `selected` already removed — so on the selected
    *application* set the classifier must lean on the OTHER (unspent) features (SEA/das/amp3th/DBIC).
    That is intended: it catches the residual spurious the dnu cut missed but the image domain flags.
    """
    astro = pd.to_numeric(d['kep.0.dnuH3Best'], errors='coerce').astype('float64')
    img   = pd.to_numeric(d['sea_power_ratio'], errors='coerce').astype('float64')
    img   = img.fillna(pd.to_numeric(d['ipd_gof_harmonic_amplitude'], errors='coerce').astype('float64'))
    snr   = pd.to_numeric(d['kep.0.snr_as'], errors='coerce').astype('float64')
    a_spur, a_real = astro > DNU_H3_CUT, astro <= DNU_H3_CUT
    i_hi,   i_lo   = img > img.quantile(image_q), img <= img.quantile(1 - image_q)
    y = pd.Series(np.nan, index=d.index, dtype='float64')
    y[a_spur & i_hi] = -1.0
    y[a_real & i_lo & (snr > snr_as_min)] = +1.0
    return y

# --- LABELS: Gaia + RV anchors (period match) -----------------------------------------------

def _gaia_orbital_P():
    frames = []
    for m in MODS:
        frames.append(_read_indexed(MG / 'grouped' / f'COMBINED_best_{m}_grouped.parquet',
                                     cols=['source_id', 'kep.0.P']))
    g = pd.concat(frames)
    g = g[~g.index.duplicated(keep='first')]
    return pd.to_numeric(g['kep.0.P'], errors='coerce').astype('float64')

def rv_labels(period_tol=0.10):
    """RV-anchor labels from the curated anchor catalogues (mechanism-orthogonal truth).
    Series source_id -> {+1 real, -1 spurious}; period-mismatched BINARIES are left UNLABELED
    (ambiguous — alias vs 2nd component, an open curation item). Rule:
        +1 real     : Keplerian RV target whose Gaia kep.0.P matches an RV period (|Pg/Prv-1| < tol);
        -1 spurious : planet host with a period-MISMATCHED Gaia orbit (short-P junk), drift orbital
                      (short-P alias), or flat-sample orbital (null with a spurious orbit);
        unlabeled   : period-mismatched BINARIES  -> not forced to spurious.
    `in_singlestar` rows are EXCLUDED (the K0A0 null is a separate class). Improving the RV curation
    (resolve mismatched binaries, add as-consistency, more samples) just changes this function ->
    retrain. That is the 'room for improvement' hook.
    """
    Pg = _gaia_orbital_P(); orb = set(Pg.index)
    lab = {}

    def _period_match(sid, sub):                       # True/False, or None if no RV period
        prv = pd.to_numeric(sub['pl_orbper'], errors='coerce').dropna()
        if len(prv) == 0:
            return None
        r = float(Pg.loc[sid]) / prv
        return bool(((r - 1).abs() < period_tol).any())

    for fn in ANCHOR_FILES['binary']:                               # matched -> +1 ; mismatch -> UNLABELED
        d = pd.read_parquet(KS / fn); d.index = d.index.astype('int64')
        for sid, sub in d.groupby(level=0):
            if bool(sub.get('in_singlestar', pd.Series(False)).any()) or sid not in orb:
                continue
            if _period_match(sid, sub):                # only the positives; leave mismatch unlabeled
                lab[sid] = 1.0
    for fn in ANCHOR_FILES['planet']:                               # matched -> +1 ; mismatch -> -1 (short-P junk)
        d = pd.read_parquet(KS / fn); d.index = d.index.astype('int64')
        for sid, sub in d.groupby(level=0):
            if bool(sub.get('in_singlestar', pd.Series(False)).any()) or sid not in orb:
                continue
            m = _period_match(sid, sub)
            if m is not None:
                lab[sid] = 1.0 if m else -1.0
    for fn in ANCHOR_FILES['drift'] + ANCHOR_FILES['flat']:                       # any orbit here is spurious by construction
        d = pd.read_parquet(KS / fn); d.index = d.index.astype('int64')
        ss = d['in_singlestar'] if 'in_singlestar' in d.columns else pd.Series(False, index=d.index)
        for sid in d.index.unique():
            if bool(ss.reindex([sid]).fillna(False).any()):
                continue
            if sid in orb:
                lab[sid] = -1.0
    return pd.Series(lab, dtype='float64')


# ===========================================================================================
# Modeling layer (shared by both notebooks): assemble -> pipeline -> train(grouped)/apply(selected)
# ===========================================================================================
MODEL_GROUPS = {'K1': ['K1A0', 'K1A2', 'K1A3'], 'K2': ['K2A0']}   # K2A0 has extra kep.1.* features

def assemble(filt, models):
    """Stack the per-model feature matrices for a model group → one feature frame (source_id index)."""
    return pd.concat([feature_matrix(load_model(filt, m), m) for m in models], axis=0)

def self_labels_grouped(models):
    """Cross-domain self-labels over a model group, computed on `grouped` (Series source_id→±1/NaN)."""
    return pd.concat([cross_domain_self_labels(load_model('grouped', m)) for m in models])

def build_pipeline(kind='logistic', n_train=None):
    """impute(median, +missing-indicator) → quantile-normal (robust to the heavy tails) → calibrated
    classifier. kind='logistic' (interpretable, class-balanced) or 'lda'. `n_train` (#training rows)
    caps n_quantiles ≤ samples so small RV folds don't trip the QuantileTransformer warning."""
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.calibration import CalibratedClassifierCV
    nq = max(10, min(1000, n_train // 2)) if n_train else 1000   # //2: CalibratedClassifierCV(cv=3) refits on folds
    clf = (LogisticRegression(max_iter=2000, class_weight='balanced')
           if kind == 'logistic' else LinearDiscriminantAnalysis())
    base = Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)),
                     ('quant',  QuantileTransformer(output_distribution='normal',
                                                    n_quantiles=nq, subsample=100_000, random_state=0)),
                     ('clf',    clf)])
    return CalibratedClassifierCV(base, cv=3, method='isotonic')

def train_apply(models, labels, kind='logistic', return_model=False):
    """Fit on the labeled `grouped` rows of a model group, apply to that group's `selected` rows.
    `labels`: Series source_id→{+1 real, -1 spurious} (NaN/absent = unlabeled). Returns P_real on selected."""
    Xg = assemble('grouped', models)
    y  = labels.reindex(Xg.index)
    tr = y.notna()
    if tr.sum() < 50 or y[tr].nunique() < 2:
        raise ValueError(f'insufficient labels for {models}: {int(tr.sum())} labeled, {y[tr].nunique()} classes')
    pipe = build_pipeline(kind, n_train=int(tr.sum())).fit(Xg.loc[tr], y.loc[tr].astype(int))
    Xl = assemble('selected', models)
    j  = list(pipe.classes_).index(1)
    p  = pd.Series(pipe.predict_proba(Xl)[:, j], index=Xl.index, name='P_real')
    return (p, pipe) if return_model else p

def score_selected(labels, kind='logistic'):
    """Run train_apply over all model groups and concatenate P_real for the whole merged selected sample."""
    return pd.concat([train_apply(g, labels, kind=kind) for g in MODEL_GROUPS.values()])

# --- validation helpers --------------------------------------------------------------------
def contamination_by_score(P_real, n_bins=5):
    """Population-prior validation (Approach 1): edge-on / high-e / median snr_as vs P_real bins,
    pooled over all selected models. Real orbits should sit at HIGH P_real with LOW edge-on/high-e."""
    parts = []
    for m in MODS:
        d = load_model('selected', m, with_ipdsea=False)
        e  = pd.to_numeric(d['kep.0.e'], errors='coerce').astype('float64')
        ac = np.abs(np.cos(pd.to_numeric(d['kep.0.i'], errors='coerce').astype('float64')))
        sa = pd.to_numeric(d['kep.0.snr_as'], errors='coerce').astype('float64')
        parts.append(pd.DataFrame({'P_real': P_real.reindex(d.index), 'e': e, 'abscosi': ac, 'snr_as': sa}))
    df = pd.concat(parts).dropna(subset=['P_real'])
    df['bin'] = pd.qcut(df['P_real'], n_bins, labels=False, duplicates='drop')
    g = df.groupby('bin')
    return pd.DataFrame({'N': g.size(), 'P_real_mid': g['P_real'].median(),
                         'high_e(>0.9)': g['e'].apply(lambda s: (s > 0.9).mean()),
                         'edge_on(|cosi|<0.25)': g['abscosi'].apply(lambda s: (s < 0.25).mean()),
                         'median_snr_as': g['snr_as'].median()})


def fit_on_grouped(models, labels, kind='logistic'):
    """Fit the pipeline on the labeled `grouped` rows of a model group. Returns (pipe, Xg) where Xg is
    the grouped feature frame (so you can also predict on grouped subsets, e.g. held-out RV)."""
    Xg = assemble('grouped', models)
    y  = labels.reindex(Xg.index); tr = y.notna()
    if tr.sum() < 50 or y[tr].nunique() < 2:
        raise ValueError(f'insufficient labels for {models}: {int(tr.sum())} labeled, {y[tr].nunique()} classes')
    pipe = build_pipeline(kind, n_train=int(tr.sum())).fit(Xg.loc[tr], y.loc[tr].astype(int))
    return pipe, Xg

def predict(pipe, X):
    """Calibrated P(real) for a fitted pipe on feature frame X (source_id index)."""
    j = list(pipe.classes_).index(1)
    return pd.Series(pipe.predict_proba(X)[:, j], index=X.index, name='P_real')

def all_self_labels():
    """Cross-domain self-labels over ALL models on grouped (Series source_id→±1/NaN)."""
    return pd.concat([cross_domain_self_labels(load_model('grouped', m)) for m in MODS])
