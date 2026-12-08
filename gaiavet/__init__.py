#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__version__ = "0.1.0"

"""
    gaiavet: vetting of Gaia astrometric orbital solutions.

    Modules
    -------
    epochs          quality of the epoch astrometry, flags per gate / window class / CCD, retention per
                    whitelist and magnitude, duplicated transits
    explorer        GaiaExplorer, exploration / normalisation / UMAP / clustering of solution tables
    features        derived features, image-domain join, physical cut and table clean-up
    labels          anchor curation (period and amplitude match) and positive / negative / unlabeled sets
    pu              PU bagging with anchored negatives, held-out validation, calibration, SHAP helpers
    orbit_reality   calibrated supervised scorer (logistic / LDA) with RV labels or cross-domain self-labels
    vae             residual variational autoencoder for tabular features (PyTorch)
    synthetic       toy solution tables, anchor catalogues and transit tables to run everything without any data
"""

from .explorer import GaiaExplorer
from .synthetic import make_synthetic_sample, make_synthetic_transits
from . import epochs, features, labels, pu

__all__ = ["GaiaExplorer", "make_synthetic_sample", "make_synthetic_transits", "epochs", "features", "labels", "pu"]
