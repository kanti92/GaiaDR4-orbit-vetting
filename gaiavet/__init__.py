#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__version__ = "0.1.0"

"""
    gaiavet: vetting of Gaia astrometric orbital solutions.

    Modules
    -------
    explorer        GaiaExplorer, exploration / normalisation / UMAP / clustering of solution tables
    features        derived features, image-domain join, physical cut and table clean-up
    labels          anchor curation (period and amplitude match) and positive / negative / unlabeled sets
    pu              PU bagging with anchored negatives, held-out validation, calibration, SHAP helpers
    orbit_reality   calibrated supervised scorer (logistic / LDA) with RV labels or cross-domain self-labels
    vae             residual variational autoencoder for tabular features (PyTorch)
    synthetic       toy solution tables and anchor catalogues to run the pipeline without any data
"""

from .explorer import GaiaExplorer
from .synthetic import make_synthetic_sample
from . import features, labels, pu

__all__ = ["GaiaExplorer", "make_synthetic_sample", "features", "labels", "pu"]
