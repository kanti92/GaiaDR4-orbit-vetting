#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gaiavet import vae  # noqa: E402


def test_train_encode_and_report():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (600, 6)).astype("float32")
    model, hist = vae.train_vae(X[:500], X[500:], d_lat=3, d_hidden=32, epochs=2, batch_size=128,
                                eval_every=1, device="cpu", verbose=False)
    assert len(hist) == 2 and {"train_loss", "val_loss", "active_units", "trustworthiness"} <= set(hist.columns)
    assert hist["beta"].iloc[0] <= hist["beta"].iloc[-1] <= 1
    mu = vae.encode(model, X, device="cpu")
    assert mu.shape == (600, 3)
    rep = vae.latent_report(model, X[500:], n_samples=100, trust_max_n=50)
    assert rep["active_units"] <= 3 and rep["kl_dim"].shape == (3,)
    xhat, mu, logvar = model(torch.tensor(X[:4]))
    assert xhat.shape == (4, 6)
