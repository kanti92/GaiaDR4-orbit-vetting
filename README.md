# GaiaDR4-orbit-vetting

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-f89939.svg)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4-9acd32.svg)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![tests](https://github.com/kanti92/GaiaDR4-orbit-vetting/actions/workflows/tests.yml/badge.svg)](https://github.com/kanti92/GaiaDR4-orbit-vetting/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

GaiaDR4-orbit-vetting is a Python package for the vetting of the orbit catalogue of the [Gaia](https://www.cosmos.esa.int/web/gaia) space mission by positive-unlabelled (PU) learning. For every star with a fitted orbit, it returns a calibrated probability that the orbit is real rather than a spurious fit, learnt from a few hundred confirmed orbits, a few tens of confirmed spurious fits and hundreds of thousands of unlabelled rows. It was developed during my work in the Gaia Data Processing and Analysis Consortium (DPAC) on the exoplanet and substellar-companion pipeline, in preparation for Gaia Data Release 4. The repository contains the code and the method. The data products, the anchor catalogues and the results belong to the consortium and are not included, so every figure on this page is made with the synthetic sample of the package. On this page, the [Summary](#summary) explains the problem and the method with animations, the [Machine learning overview](#machine-learning-overview) lists the data, labels, models and validation, and the [Quickstart](#quickstart) runs the whole pipeline on the synthetic sample in a few minutes. [docs/background.md](docs/background.md) gives more detail on the data, the labels and the other tools of the package.

## Summary

- **THE TASK.** Gaia is a space telescope of the European Space Agency that measures the positions of about two billion stars on the sky. Its fourth data release is based on 5.5 years of observations, during which the satellite spins and its two telescopes sweep the sky, measuring each star dozens of times (Fig. 1a). A single star moves on the sky along a straight line, its proper motion, plus a yearly loop, its parallax. A star with an unseen companion, a planet or a faint star, also wobbles around the centre of mass it shares with the companion (Fig. 1b). When this wobble is significant, the Gaia pipeline fits a Keplerian orbit to it, the same two-body orbit that describes the planets around the Sun (Fig. 1c). The result is a catalogue with one row per star, with the fitted orbital parameters and the diagnostics of the fit (Fig. 1d). A fraction of these orbits are not real, and nothing in the row says which. The task is to classify every row as a **real orbit** or a **spurious fit**, with a calibrated probability, so that a user can choose the operating point.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gaia_data_dark.gif">
    <img alt="Gaia spins and its two telescopes sweep the sky, every pass over one star adds a position, the positions follow a straight line, a yearly parallax loop and a small wobble, the single-star model is fitted and removed, a Keplerian orbit is fitted to the wobble, and the orbit becomes one row of the catalogue among many others, with a question mark in the column real" src="docs/figures/gaia_data.gif">
  </picture>

  <p align="center"><sub><b>Figure 1</b> &nbsp;·&nbsp; <i>From the scans of Gaia to one row of the orbit catalogue, simulated. (a) The satellite scans the sky. (b) The positions of one star over 5.5 years. (c) The wobble left by the single-star model, and its Keplerian fit. (d) The row of the star in the catalogue</i></sub></p>

- **WHY THE BASELINE FAILS.** A spurious fit is an orbit that the pipeline found where there is none, or a wrong orbit where there is a real one. The two typical cases are a companion on an orbit much longer than the data, whose short arc is fitted with a shorter and smaller orbit that does not exist (Fig. 2a), and an artefact of the scanning pattern of the satellite that happens to look periodic. Both have signal and pass many quality checks. The current practice is a set of threshold cuts on a handful of quality indicators, with a wide and a tight selection. Each cut is a threshold on one indicator, so a selection is a box in the space of the indicators, while real orbits and spurious fits overlap along its edges. A wide selection keeps many spurious fits, a tight one loses many real orbits, and no box does both (Fig. 2b).

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/cuts_dark.gif">
    <img alt="A companion on a 40-year orbit observed for 5.5 years, whose arc is fitted by a much shorter and smaller orbit plus a straight line, and the rows of the synthetic sample in the plane astrometric signal-to-noise ratio against significance of the period, with a wide and a tight threshold selection drawn as boxes and the rows coloured by their truth" src="docs/figures/cuts.gif">
  </picture>

  <p align="center"><sub><b>Figure 2</b> &nbsp;·&nbsp; <i>Why threshold cuts fail. (a) A companion on a 40-year orbit seen for 5.5 years, fitted by a much shorter and smaller orbit. (b) A wide and a tight selection on the synthetic sample, coloured by its truth, real orbits in green and spurious fits in red, and what each selection keeps and loses</i></sub></p>

- **LABELS FROM RADIAL VELOCITY.** Labels are scarce and one-sided, which makes this a positive-unlabelled learning problem rather than a standard supervised one. They come from radial velocity, the periodic Doppler shift of the light of the star, an independent technique that knows nothing about the scanning of Gaia. Positives, a few hundred rows, are stars whose radial-velocity orbit agrees with the Gaia orbit in period and amplitude, so the Gaia fit has recovered a real orbit (Fig. 3a, top). Negatives, a few tens of rows, are stars where radial velocity proves the Gaia orbit wrong, such as a slow drift that Gaia fitted as a short orbit (Fig. 3a, bottom). Everything else, hundreds of thousands of rows, is unlabelled (Fig. 3b), and it is not a clean negative set, since it holds real orbits that nobody has confirmed yet, in unknown proportion (Fig. 3c). A classifier trained with the unlabelled rows as negatives would learn that real orbits are negative.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/labels_dark.gif">
    <img alt="Two radial-velocity curves against the Gaia orbit, one that agrees and makes a positive and one slow drift that makes a negative, then the positives, negatives and unlabelled rows of the synthetic sample in the plane of Figure 2b, and the unlabelled set shown as a mixture of real orbits and spurious fits" src="docs/figures/labels.gif">
  </picture>

  <p align="center"><sub><b>Figure 3</b> &nbsp;·&nbsp; <i>Labels from radial velocity. (a) A radial-velocity curve that agrees with the Gaia orbit (positive), and a slow drift where Gaia fitted an orbit (negative). (b) The three label sets of the synthetic sample. (c) What the unlabelled set holds</i></sub></p>

  The labels also hide a trap. Radial-velocity surveys observe bright, nearby stars, so brightness and distance separate the labelled rows from the rest of the table, with no relation to whether the orbit is real. A model that sees these columns learns the survey instead of the orbit, and looks excellent on every validation metric. Every model of the package is therefore built on features of the mechanism only, namely the significance of the orbit, the goodness of fit, the scan-angle harmonics and how well constrained the period is, and the brightness and distance columns are held out on purpose.

- **PU BAGGING WITH ANCHORED NEGATIVES.** The main scorer is out-of-bag PU bagging. Each bag trains a classifier of the positives against a random draw of the unlabelled rows, and every row is scored only by the bags that did not train on it, averaged over the bags (Fig. 4). The twist is that the confirmed negatives are anchored in every bag. Mixed into the unlabelled set they would be diluted to nothing, tens among hundreds of thousands. Anchored, they compete with the few hundred random draws of each bag and teach the classifier the spurious mode that no quality indicator sees, the short orbit fitted to the arc of a long one. Each bag trains an ensemble of four model families (LightGBM, XGBoost, histogram gradient boosting and extremely randomised trees) and averages them, with optional monotonic constraints as physics priors.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pu_bagging_dark.gif">
    <img alt="Bag after bag, the training set of the bag with the positives, the anchored negatives and a new random draw of unlabelled rows, the out-of-bag score of the unlabelled rows averaged over the bags so far, and its distribution for the real orbits and the spurious fits, which separate" src="docs/figures/pu_bagging.gif">
  </picture>

  <p align="center"><sub><b>Figure 4</b> &nbsp;·&nbsp; <i>PU bagging with anchored negatives on the synthetic sample. (a) The training set of one bag. (b) The out-of-bag score of the unlabelled rows, averaged over the bags so far. (c) Its distribution for the real orbits and the spurious fits of the unlabelled set, a truth that the model never sees</i></sub></p>

- **CALIBRATION AND OPERATING POINT.** Validation uses held-out labels of both classes. The positives are hidden in turn, and four fifths of the negatives are anchored to score the unseen fifth, so the generalisation to unseen spurious fits is measured, not assumed (Fig. 5a). A Platt calibration, fitted on these held-out scores only, maps the bagged score to `p_real` (Fig. 5b), and the operating threshold is read off the curve of completeness against contamination (Fig. 5c). The held-out labels are not in the proportion of the table, so `p_real` ranks and compares rows, it is not an occurrence rate. SHAP values of one model of the ensemble check that no confounder has crept back in.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/calibration_dark.gif">
    <img alt="The held-out scores of the hidden positives and negatives, the logistic calibration from score to p_real, and the curve of completeness against contamination with a point that moves as the threshold on p_real changes" src="docs/figures/calibration.gif">
  </picture>

  <p align="center"><sub><b>Figure 5</b> &nbsp;·&nbsp; <i>Calibration and operating point on the synthetic sample. (a) Held-out scores of the positives and the negatives. (b) Platt calibration from score to p_real. (c) Completeness against contamination as the threshold on p_real moves</i></sub></p>

- **OUTPUT AND OTHER TOOLS.** The output is one `p_real` per row (Fig. 6). None of the orbital parameters of Fig. 6 enters the model, so these planes check that the score does not carve a regime of its own. Two more tools complete the package. An explorer embeds the quality features with UMAP and clusters them (HDBSCAN, EVoC or KMeans), with a residual variational autoencoder as an alternative latent space, so that the clustering can disagree with the threshold cuts in a useful way. A calibrated supervised baseline (logistic regression or LDA with isotonic calibration) gives an interpretable score, trained either on the radial-velocity labels or on Gaia-only self-labels from the agreement of two independent measurements of the same cause.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/orbital_planes_dark.png">
    <img alt="The unlabelled rows of the synthetic sample in the planes period against mass function, cosine of the inclination and eccentricity, coloured by p_real" src="docs/figures/orbital_planes.png">
  </picture>

  <p align="center"><sub><b>Figure 6</b> &nbsp;·&nbsp; <i>Output of the scorer, every unlabelled row of the synthetic sample in three planes of orbital parameters, coloured by p_real</i></sub></p>

## Machine learning overview

- **Problem.** Binary classification of tabular data with positive-unlabelled labels. A few hundred positives, a few tens of negatives and hundreds of thousands of unlabelled rows that mix both classes in unknown proportion, with a selection bias of the labels that must be kept out of the features.
- **Data.** One row per star with a few dozen columns of fitted parameters and fit diagnostics. Derived signal-to-noise features, a physical cut and the clean-up of missing and corrupted values, and a synthetic generator with the same column layout for the tests, the notebooks and the figures.
- **Labels.** Positives curated by the agreement of the period (within 15 %) and of the amplitude with an external radial-velocity orbit, negatives from radial-velocity drifts and flat curves, and filters on the survey footprint and on single-star fits.
- **Models.** Out-of-bag PU bagging with anchored negatives over an ensemble of LightGBM, XGBoost, histogram gradient boosting and extremely randomised trees, with optional monotonic constraints. A calibrated logistic regression or LDA baseline with a quantile-normal transform and isotonic calibration. UMAP with HDBSCAN, EVoC or KMeans, and a residual variational autoencoder in PyTorch with KL warm-up, for exploration.
- **Validation.** Held-out positives in k folds (with the AUROC against the unlabelled background) and held-out anchored negatives, a Platt calibration fitted on held-out scores only and checked out of fold, the completeness–contamination curve for the operating point, and SHAP values to catch confounders.
- **Engineering.** A pip-installable package with optional extras, a pytest suite on synthetic data run by GitHub Actions on Python 3.10 and 3.12, four notebooks, and the scripts that make the figures of this page.

## Quickstart

```bash
git clone https://github.com/kanti92/GaiaDR4-orbit-vetting.git
cd GaiaDR4-orbit-vetting
pip install -e .[boosting]       # numpy, pandas, scikit-learn, ... + lightgbm, xgboost
```

The whole pipeline runs on a synthetic sample with the column layout of the Gaia orbital solutions, without any data file.

```python
from gaiavet import make_synthetic_sample, features, labels, pu

s = make_synthetic_sample(n_sources=30000, seed=0)
orbit, drift, flat = (labels.filter_anchors(s[k]) for k in ("orbit", "drift", "flat"))

df = features.add_derived_features(s["table"])
df = features.physical_cut(df, "kep.0.fmass", 0, 1)
df = features.clean_table(df, keep=features.DEFAULT_FEATURES)
df = labels.build_labels(df, orbit, {"drift": drift, "flat": flat}, tol=0.15, as_frac=1.0)
P, N, U = labels.index_sets(df)

X = features.feature_matrix(df, features.DEFAULT_FEATURES)
fam = pu.make_families(X)
df["pu_score"] = pu.score_unlabeled(fam, P, U, N, n_bags=50)
pos = pu.cv_positives(fam, P, U, N)        # held-out positives (and AUROC against the background)
neg = pu.cv_negatives(fam, P, U, N)        # held-out negatives
cal = pu.fit_calibration(pos["held"], neg["held"])
df["p_real"] = pu.apply_calibration(cal, df["pu_score"])
curve = pu.completeness_contamination(*pu.honest_calibration(pos["held"], neg["held"]))
```

The notebooks run these steps with the figures. [`01_explore_and_cluster`](notebooks/01_explore_and_cluster.ipynb) covers the explorer and the clustering, [`02_pu_orbit_scoring`](notebooks/02_pu_orbit_scoring.ipynb) the full PU pipeline, [`03_orbit_reality_supervised`](notebooks/03_orbit_reality_supervised.ipynb) the supervised baseline and [`04_vae_latent_space`](notebooks/04_vae_latent_space.ipynb) the variational autoencoder. The installation extras, real tables and anchor catalogues and the notebooks are described in [docs/usage.md](docs/usage.md).

## Repository layout

| File | Role |
|---|---|
| `gaiavet/explorer.py` | `GaiaExplorer`, multi-table exploration, cleaning, normalisation, UMAP, clustering, plots |
| `gaiavet/features.py` | derived features, image-domain join, physical cut, table clean-up, feature matrix |
| `gaiavet/labels.py` | anchor filtering, recovered-orbit curation (period and amplitude match), label sets |
| `gaiavet/pu.py` | PU bagging with anchored negatives, model families, held-out validation, calibration, operating curve, SHAP helpers |
| `gaiavet/orbit_reality.py` | calibrated supervised scorer, radial-velocity labels and cross-domain self-labels |
| `gaiavet/vae.py` | residual variational autoencoder, training with KL warm-up, latent diagnostics |
| `gaiavet/synthetic.py` | synthetic solution tables and anchor catalogues |
| `notebooks/` | the four notebooks above |
| `docs/` | [background](docs/background.md), [usage](docs/usage.md), the figures of this page and the scripts that make them |
| `tests/` | pytest suite on the synthetic sample, run by the GitHub Actions workflow |

## Development

The tests build a synthetic sample and check the anchor curation (mismatched periods are never positives, a tighter tolerance only removes positives), the label sets (disjoint and complete), the derived features and the clean-up, the bagging (anchored rows are never scored, out-of-bag counts, reproducibility with a seed, separation of the two synthetic populations), the held-out validation and the calibration (monotonic, honest out of fold), the explorer, the supervised baseline and the variational autoencoder.

```bash
pip install -e .[dev,vae]
ruff check .      # linter (syntax errors, undefined names, unused imports)
pytest -q         # test suite, about half a minute on a laptop
```

The same two commands run in GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) on Python 3.10 and 3.12 for every push to `main` and every pull request. The figures of this page are made by [`docs/make_data_animation.py`](docs/make_data_animation.py) (Fig. 1) and [`docs/make_method_animations.py`](docs/make_method_animations.py) (Figs. 2 to 6).

## Related work

The stage before this one, the quality analysis of the individual measurements that feed the fits (processing flags per gate, window class and CCD, retention curves of flag whitelists against magnitude, duplicated transits), lives in [GaiaDR4-epoch-flags](https://github.com/kanti92/GaiaDR4-epoch-flags).

The closest published approach is Sahlmann & Gómez (2025), who search for substellar-companion outliers among the Gaia DR3 astrometric orbits with an ensemble of gradient-boosting and balanced random-forest classifiers and discard the same proximity confounders. It has confirmed positives but no set of confirmed spurious solutions to train against, so the alias mode surfaces only by hand after the fact. The anchored negatives of this package are what turns that failure mode into a supervised one.

## Author

Carles Cantero Mitjans, Department of Astronomy, University of Geneva. [LinkedIn](https://www.linkedin.com/in/carlescantero) · [ORCID](https://orcid.org/0000-0003-2073-782X)

## License

MIT, see [LICENSE](LICENSE).
