# GaiaDR4-orbit-vetting

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-f89939.svg)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4-9acd32.svg)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)](https://pytorch.org/)
[![tests](https://github.com/kanti92/GaiaDR4-orbit-vetting/actions/workflows/tests.yml/badge.svg)](https://github.com/kanti92/GaiaDR4-orbit-vetting/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Machine-learning vetting of the orbit catalogue of the [Gaia](https://www.cosmos.esa.int/web/gaia) space mission. The catalogue lists, for hundreds of thousands of stars, an orbit fitted to the motion of the star, and a fraction of those orbits are not real. The package answers one question per star, **is this orbit real, or is it a spurious fit?**, with a calibrated probability instead of a yes/no threshold. It was developed during my work in the Gaia Data Processing and Analysis Consortium (DPAC) on the exoplanet and substellar-companion pipeline, in preparation for Gaia Data Release 4. It also contains the quality analysis of the individual measurements that feed the fits, the stage that comes before any orbit exists. This repository contains the code and the method. The data products, the anchor catalogues and the results belong to the consortium and are not included.

## The problem

### The data

Gaia is a space telescope of the European Space Agency that has measured the position on the sky of about two billion stars, roughly a hundred times each, over ten years. A star with an unseen companion, a planet or a faint star, does not move in a straight line, it wobbles around the common centre of mass. When the wobble is significant the Gaia pipeline fits a Keplerian orbit to it, the same two-body orbit that describes the planets around the Sun.

The outcome is a table with one row per star and a few dozen columns. Some columns are the fitted orbital parameters, the period, the eccentricity, the inclination and the angular size of the wobble. The rest are diagnostics of the fit, how significant the orbit is against a no-orbit model, how good the fit is, how large the residuals are, how well constrained the period is, and the amplitude of harmonics tied to the scanning pattern of the satellite. Nothing in the table says whether a row is a real orbit or not.

Each row rests on a few tens of transits of the star across the focal plane, and each transit on nine CCD measurements. Every measurement carries a processing flag, the gate that shortened the exposure if the star is bright, and the class of the read-out window. Which flag values are accepted decides how many measurements of a star reach the fit, and a whitelist that is too narrow discards the brightest stars, precisely the ones the confirmation surveys know best.

### The task

Each row has to be classified as a **real orbit** or a **spurious fit**, and the output should be a probability, so that a user can choose the operating point. A spurious fit is an orbit that the pipeline found where there is none, or a wrong orbit where there is a real one. The two typical cases are a binary star whose orbit is much longer than the ten years of data, so that the short arc observed is fitted with a shorter, smaller orbit that does not exist, and an artefact of the scanning pattern of the satellite that happens to look periodic. Both have signal, both pass many quality checks. The current practice is a set of threshold cuts on a handful of quality indicators (a wide and a tight selection). Cuts are axis-aligned, they lose real companions that fall just below one threshold and keep spurious fits that pass every cut.

### The labels

Labels are scarce and one-sided, which is what makes this a machine-learning problem rather than a supervised classification exercise.

- **Positives**, a few hundred rows, are stars whose companion has also been seen with an independent technique, radial velocity, the periodic Doppler shift of the light of the star. Radial velocity knows nothing about the scanning pattern of Gaia, so when the period and the amplitude of the Gaia orbit agree with the radial-velocity orbit, the Gaia fit has recovered a real orbit. A companion merely listed in a catalogue is not enough, the fit must have recovered it.
- **Negatives**, a few tens of rows, are stars where radial velocity proves the Gaia orbit wrong, a slow drift that Gaia fitted as a short orbit, or a star with a flat radial-velocity curve and a fitted orbit anyway.
- **Everything else is unlabelled**, hundreds of thousands of rows, and it is *not* a clean negative set. It contains real orbits of companions that nobody has confirmed yet, in unknown proportion. Training a classifier with the unlabelled rows as negatives teaches it that real orbits are negative. This is the setting of positive-unlabelled (PU) learning.

### The trap

Radial-velocity surveys observe bright, nearby stars. Brightness and distance therefore separate the labelled rows from the bulk of the table, with no relation to whether the orbit is real. A model that sees these columns learns the survey, not the orbit. It scores the confirmed negatives high because they are also bright and nearby, and it looks excellent on every validation metric. Every model in this repository is built on *mechanism* features only, significance of the orbit, goodness of fit, scan-angle harmonics, how well constrained the period is, and the brightness and distance columns are held out on purpose.

## What the package does

Four complementary tools, in `gaiavet/`.

**Quality of the epoch astrometry** (`epochs.py`). The upstream stage. On a per-CCD table (one row per source, transit and CCD) it attaches the photometry, converts fluxes to magnitudes, numbers the CCD columns, and tabulates which flag values appear with which gates, window classes and CCD columns, per magnitude window. Its main product is the **retention curve**, the fraction of the measurements of each star that a flag whitelist keeps as a function of magnitude, compared between a baseline whitelist and candidate extensions, which is how a flag that only penalises bright stars is identified and a whitelist is argued for. It also finds transits duplicated within a few seconds, a book-keeping artefact that would otherwise count twice in the fit.

**Exploration and clustering** (`explorer.py`, class `GaiaExplorer`). Holds the candidate table and the subsets that pass the cuts, cleans them, recommends and applies a per-feature normalisation, embeds the quality features with UMAP and clusters them (EVoC, HDBSCAN or KMeans). The cut membership is never a clustering feature, only a colour, so the clustering can disagree with the cuts in a useful way, cut-passers inside a junk cluster are candidate false positives, and sources outside the cuts inside the dense "companion" cluster are candidate recoveries. A residual variational autoencoder (`vae.py`) offers an alternative latent space, with the diagnostics that tell a useful one from a collapsed one.

**PU bagging with anchored negatives** (`pu.py`, `labels.py`, `features.py`). The main scorer. Out-of-bag PU bagging trains many classifiers of the positives against random draws of the unlabeled set and averages, for every source, the predictions of the models that never saw it. The twist is that the confirmed negatives are **anchored in every bag**. Dumped into the unlabeled set they are diluted to nothing, tens among hundreds of thousands; anchored, they compete with the few hundred random "negatives" of each bag and teach the classifier the one spurious mode that no quality flag or image feature sees, the short-period alias. Each bag trains an ensemble of model families (LightGBM, XGBoost, histogram gradient boosting, extremely randomised trees) and averages them, with optional monotonic constraints as physics priors. Validation uses held-out labels of *both* classes, hiding positives in turn and anchoring four fifths of the negatives to score the unseen fifth, so the generalisation to unseen spurious modes is measured, not assumed. A Platt calibration fitted on those held-out scores only maps the bagged score to `p_real`, and the operating threshold is read off the completeness-versus-contamination curve, never off feature scatters. SHAP values of a single model of the ensemble check that no confounder has crept back in.

![Orbital parameter space of the synthetic sample coloured by p_real](docs/orbital_planes_synthetic.png)

*Output of the PU scorer on the synthetic sample of `gaiavet.synthetic` (notebook 02). Each point is an unlabeled solution in the planes period versus mass function, cosine of the inclination and eccentricity, coloured by its calibrated score `p_real`. None of these physical parameters enters the model, so the view is a check that the score does not carve a regime of its own. The data are synthetic, generated by the package, not Gaia data, and the figure illustrates the form of the output, not a result.*

**Calibrated supervised baseline** (`orbit_reality.py`). An interpretable per-source score trained on the full candidate table and applied to the delivered selection, with an impute, quantile-normal, class-balanced logistic regression (or LDA) and isotonic calibration pipeline on the mechanism features plus the image-domain indicators. Two label sources share the backbone, the RV anchors above and Gaia-only *cross-domain self-labels*, the agreement of the astrometric third-harmonic signature and the image-domain power ratio, two independent measurements of the same partial-resolution cause, which gives a non-circular label without any external catalogue.

## Installation

```bash
git clone https://github.com/kanti92/GaiaDR4-orbit-vetting.git
cd GaiaDR4-orbit-vetting
pip install -e .                       # numpy, pandas, scikit-learn, matplotlib, seaborn, pyarrow
pip install -e .[boosting,clustering]  # + lightgbm, xgboost, umap-learn, hdbscan
pip install -e .[vae,shap]             # + torch, shap
```

LightGBM and XGBoost are optional, the ensemble falls back to the scikit-learn families when they are missing. Python 3.10 or later.

## Usage

Everything runs end to end on a synthetic sample with the column layout of the Gaia orbital solutions, so you can try the pipeline without any data file.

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

On real tables, replace the synthetic sample by your `pd.read_parquet` calls and your anchor catalogues. `labels.build_labels` expects the anchors to carry the catalogue period (`pl_orbper`) and, if available, the RV minimum astrometric signature (`pl_assini_mas`), plus the optional footprint and single-star flags handled by `labels.filter_anchors`. `orbit_reality.configure` points the supervised baseline to a directory of per-model tables.

The upstream stage runs on its own synthetic transit table.

```python
from gaiavet import make_synthetic_transits, epochs

s = make_synthetic_transits(n_sources=400, seed=0)
df = epochs.add_magnitudes(epochs.attach_source_columns(s["transits"], s["sources"],
                                                        [c for c in s["sources"].columns if c.startswith("phot_")]))
df = epochs.add_ccd_index(df)
epochs.flag_fractions(df, by="gate", top=5)                                   # which flags come with which gate
long, summary = epochs.retention_by_magnitude(df, {"baseline": [0], "extended": [0, 4096, 1024]})
epochs.plot_retention(long)                                                   # measurements kept per star vs magnitude
per_source, dups = epochs.duplicate_transits(df, threshold_s=100)
```

## Notebooks

| Notebook | Content |
|---|---|
| [`00_epoch_quality_flags.ipynb`](notebooks/00_epoch_quality_flags.ipynb) | flags per gate, window class and CCD column, retention curves of two whitelists versus magnitude, duplicated transits |
| [`01_explore_and_cluster.ipynb`](notebooks/01_explore_and_cluster.ipynb) | `GaiaExplorer` on a table and its cut subsets, normalisation, UMAP, HDBSCAN, purity of the clusters in the cuts |
| [`02_pu_orbit_scoring.ipynb`](notebooks/02_pu_orbit_scoring.ipynb) | the full PU pipeline, anchors, labels, features, bagging, held-out validation, calibration, operating curve, SHAP |
| [`03_orbit_reality_supervised.ipynb`](notebooks/03_orbit_reality_supervised.ipynb) | the calibrated logistic baseline with self-labels and with RV anchors (needs the per-model tables on disk) |
| [`04_vae_latent_space.ipynb`](notebooks/04_vae_latent_space.ipynb) | residual VAE on the quality features, latent diagnostics, latent planes |

The notebooks are stored without outputs. All but the third run on the synthetic samples in a few minutes on a laptop.

## Repository layout

| File | Role |
|---|---|
| `gaiavet/epochs.py` | per-CCD table preparation, flags per gate / window class / CCD column, retention per whitelist and magnitude, duplicated transits |
| `gaiavet/explorer.py` | `GaiaExplorer`, multi-table exploration, cleaning, normalisation, UMAP, clustering, plots |
| `gaiavet/features.py` | derived features, image-domain join, physical cut, table clean-up, feature matrix |
| `gaiavet/labels.py` | anchor filtering, recovered-orbit curation (period and amplitude match), label sets |
| `gaiavet/pu.py` | PU bagging with anchored negatives, model families, held-out validation, calibration, operating curve, SHAP helpers |
| `gaiavet/orbit_reality.py` | calibrated supervised scorer, RV labels and cross-domain self-labels, train on the full table, apply to the delivered selection |
| `gaiavet/vae.py` | residual VAE, training with KL warm-up, latent diagnostics |
| `gaiavet/synthetic.py` | synthetic solution tables, anchor catalogues and transit tables |
| `notebooks/` | the five notebooks above |
| `tests/` | pytest suite on the synthetic sample, run by the GitHub Actions workflow |

## Development

```bash
pip install -e .[dev,vae]
ruff check .      # linter (syntax errors, undefined names, unused imports)
pytest -q         # test suite, about half a minute on a laptop
```

The tests build a synthetic sample and check the anchor curation (mismatched periods are never positives, a tighter tolerance only removes positives), the label sets (disjoint and complete), the derived features and the clean-up, the bagging (anchored rows are never scored, out-of-bag counts, reproducibility with a seed, separation of the two synthetic populations), the held-out validation and calibration (monotonic, honest out-of-fold), the explorer (membership columns, cleaning, normalisation), the supervised pipeline, the VAE and the epoch tools (magnitude round trip, CCD numbering, flag fractions summing to one, a superset whitelist never keeping less, injected duplicates recovered). The same two commands run in GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) on Python 3.10 and 3.12 for every push to `main` and every pull request.

## Related work

The closest published approach is Sahlmann & Gómez (2025), who search for substellar-companion outliers among the Gaia DR3 astrometric orbits with an ensemble of gradient-boosting and balanced random-forest classifiers and discard the same proximity confounders. It has confirmed positives but no set of confirmed spurious solutions to train against, so the alias mode surfaces only by hand after the fact. The anchored negatives of this package are the asset that turns that failure mode into a supervised one.

## Author

Carles Cantero Mitjans, Department of Astronomy, University of Geneva. [LinkedIn](https://www.linkedin.com/in/carlescantero) · [ORCID](https://orcid.org/0000-0003-2073-782X)

## License

MIT, see [LICENSE](LICENSE).
