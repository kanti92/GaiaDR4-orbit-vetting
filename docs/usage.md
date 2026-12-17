# Usage

## Installation

```bash
git clone https://github.com/kanti92/GaiaDR4-orbit-vetting.git
cd GaiaDR4-orbit-vetting
pip install -e .                       # numpy, pandas, scikit-learn, matplotlib, seaborn, pyarrow
pip install -e .[boosting,clustering]  # + lightgbm, xgboost, umap-learn, hdbscan
pip install -e .[vae,shap]             # + torch, shap
```

LightGBM and XGBoost are optional, the ensemble falls back to the scikit-learn families when they are missing. Python 3.10 or later.

## Real tables

The [Quickstart](../README.md#quickstart) runs on the synthetic sample of `gaiavet.synthetic`. On real tables, replace the synthetic sample by your `pd.read_parquet` calls and your anchor catalogues.

- `labels.build_labels` expects the orbit anchors to carry the catalogue period (`pl_orbper`) and, if available, the radial-velocity minimum astrometric signature (`pl_assini_mas`).
- `labels.filter_anchors` drops anchors outside the survey footprint and single-star fits, from the optional columns `in_footprint` and `in_singlestar`.
- `features.DEFAULT_FEATURES` lists the features of the PU scorer and `features.CONFOUNDERS` the columns kept out of every model.
- `orbit_reality.configure` (or the environment variable `GAIAVET_ROOT`) points the supervised baseline to a directory of per-model tables, nothing is hard-coded.

## Notebooks

| Notebook | Content |
|---|---|
| [`01_explore_and_cluster.ipynb`](../notebooks/01_explore_and_cluster.ipynb) | `GaiaExplorer` on a table and its cut subsets, normalisation, UMAP, HDBSCAN, purity of the clusters in the cuts |
| [`02_pu_orbit_scoring.ipynb`](../notebooks/02_pu_orbit_scoring.ipynb) | the full PU pipeline, anchors, labels, features, bagging, held-out validation, calibration, operating curve, SHAP |
| [`03_orbit_reality_supervised.ipynb`](../notebooks/03_orbit_reality_supervised.ipynb) | the calibrated logistic baseline with self-labels and with radial-velocity anchors (needs the per-model tables on disk) |
| [`04_vae_latent_space.ipynb`](../notebooks/04_vae_latent_space.ipynb) | residual VAE on the quality features, latent diagnostics, latent planes |

The notebooks are stored without outputs. The first, second and fourth run on the synthetic sample in a few minutes on a laptop.

## Figures

The figures of the README are made on the synthetic sample by two scripts, each for the light and the dark themes of GitHub.

```bash
python docs/make_data_animation.py --theme light     # Figure 1
python docs/make_data_animation.py --theme dark
python docs/make_method_animations.py                # Figures 2 to 6, both themes, a few minutes
```
