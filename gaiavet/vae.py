#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Residual variational autoencoder for tabular solution features (PyTorch).

    Used to learn a low-dimensional latent space of the fit-quality features, as an alternative to
    UMAP for the exploration and clustering of the candidate table. Includes the latent diagnostics
    (active units, KL per dimension, effective rank, trustworthiness) that tell a collapsed or
    redundant latent space from a useful one.
"""

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class TabDataset(Dataset):
    def __init__(self, X):
        self.X = torch.tensor(np.asarray(X), dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx]


class ResidualBlock(nn.Module):
    def __init__(self, d, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.silu(self.fc1(x))
        h = self.drop(h)
        h = self.fc2(h)
        return F.silu(x + h)


class ResVAE(nn.Module):
    """Encoder d_in -> d_hidden -> residual blocks -> (mu, logvar); symmetric decoder."""

    def __init__(self, d_in, d_lat=16, d_hidden=256, n_res=2, dropout=0.0):
        super().__init__()
        self.enc_in = nn.Linear(d_in, d_hidden)
        self.enc_res = nn.Sequential(*[ResidualBlock(d_hidden, dropout) for _ in range(n_res)])
        self.mu = nn.Linear(d_hidden, d_lat)
        self.logvar = nn.Linear(d_hidden, d_lat)
        self.dec_in = nn.Linear(d_lat, d_hidden)
        self.dec_res = nn.Sequential(*[ResidualBlock(d_hidden, dropout) for _ in range(n_res)])
        self.dec_out = nn.Linear(d_hidden, d_in)

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def encode(self, x):
        h = self.enc_res(F.silu(self.enc_in(x)))
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.dec_out(self.dec_res(F.silu(self.dec_in(z))))

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.reparam(mu, logvar)), mu, logvar


def vae_loss(x, xhat, mu, logvar, beta=1.0):
    """Smooth-L1 reconstruction plus beta times the KL to the unit Gaussian."""
    recon = F.smooth_l1_loss(xhat, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl, recon.detach(), kl.detach()


# ------------------------------------------------------------------------------------------------
# Latent diagnostics
# ------------------------------------------------------------------------------------------------
def kl_per_dim(mu, logvar):
    return (0.5 * (mu**2 + np.exp(logvar) - 1.0 - logvar)).mean(axis=0)


def active_units(mu, var_thr=1e-2):
    v = mu.var(axis=0)
    return int((v > var_thr).sum()), v


def corr_mean_abs(mu):
    C = np.nan_to_num(np.corrcoef(mu, rowvar=False))
    return float(np.mean(np.abs(C[~np.eye(C.shape[0], dtype=bool)])))


def effective_rank(mu, eps=1e-12):
    w = np.clip(np.linalg.eigvalsh(np.cov(mu, rowvar=False)), 0, None)
    if w.sum() <= eps:
        return 0.0
    p = w / w.sum()
    return float(np.exp(-np.sum(p * np.log(p + eps))))


def latent_report(model, X, device="cpu", n_samples=20_000, trust_k=15, trust_max_n=5000, var_thr=1e-2, seed=0):
    """Latent-space diagnostics on (a sample of) X: active units, mean |corr|, effective rank, trustworthiness."""
    from sklearn.manifold import trustworthiness
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype="float32")
    if len(X) > n_samples:
        X = X[rng.choice(len(X), n_samples, replace=False)]
    mu, logvar = encode(model, X, device=device, return_logvar=True)
    kl = kl_per_dim(mu, logvar)
    au, _ = active_units(mu, var_thr)
    n_tw = min(trust_max_n, len(X))
    sel = rng.choice(len(X), n_tw, replace=False) if n_tw < len(X) else np.arange(len(X))
    return {"active_units": au, "corr_abs": corr_mean_abs(mu), "erank": effective_rank(mu),
            "trustworthiness": float(trustworthiness(X[sel], mu[sel], n_neighbors=trust_k)),
            "kl_dim": kl}


# ------------------------------------------------------------------------------------------------
# Training and encoding
# ------------------------------------------------------------------------------------------------
def encode(model, X, batch_size=8192, device="cpu", return_logvar=False):
    """Latent means (and log-variances) of X."""
    model.eval()
    mus, lvs = [], []
    with torch.no_grad():
        for xb in DataLoader(TabDataset(X), batch_size=batch_size, shuffle=False):
            mu, lv = model.encode(xb.to(device))
            mus.append(mu.cpu().numpy())
            lvs.append(lv.cpu().numpy())
    mu = np.concatenate(mus)
    return (mu, np.concatenate(lvs)) if return_logvar else mu


def train_vae(X_train, X_val=None, d_lat=16, d_hidden=256, n_res=2, dropout=0.0, epochs=30, batch_size=2048,
              lr=1e-3, warm_frac=0.3, beta_max=1.0, clip=1.0, eval_every=10, device=None, seed=0, verbose=True):
    """Train a ResVAE with a linear KL warm-up and gradient clipping.

    Parameters
    ----------
    X_train, X_val : arrays (n, d) of normalised features (X_val optional).
    warm_frac : float
        Fraction of the epochs over which beta grows linearly from 0 to beta_max.
    beta_max : float
        Final weight of the KL term (below 1 trades disentanglement for more active latent units).
    eval_every : int
        Compute the latent diagnostics on X_val every this many epochs (and at the first and last).

    Returns
    -------
    model, history (DataFrame with one row per epoch)
    """
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    X_train = np.asarray(X_train, dtype="float32")
    model = ResVAE(X_train.shape[1], d_lat, d_hidden, n_res, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    train_loader = DataLoader(TabDataset(X_train), batch_size=batch_size, shuffle=True)
    val_loader = None if X_val is None else DataLoader(TabDataset(np.asarray(X_val, dtype="float32")),
                                                         batch_size=batch_size, shuffle=False)
    warm_epochs = max(1, int(warm_frac * epochs))
    history = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        beta = beta_max * min(1.0, ep / warm_epochs)
        model.train()
        tot = np.zeros(3)
        n = 0
        for xb in train_loader:
            xb = xb.to(device)
            xhat, mu, logvar = model(xb)
            loss, rec, kl = vae_loss(xb, xhat, mu, logvar, beta)
            opt.zero_grad()
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += np.array([loss.item(), rec.item(), kl.item()]) * len(xb)
            n += len(xb)
        row = {"epoch": ep, "beta": beta, "train_loss": tot[0] / n, "train_rec": tot[1] / n, "train_kl": tot[2] / n}
        if val_loader is not None:
            model.eval()
            tot = np.zeros(3)
            n = 0
            with torch.no_grad():
                for xb in val_loader:
                    xb = xb.to(device)
                    xhat, mu, logvar = model(xb)
                    loss, rec, kl = vae_loss(xb, xhat, mu, logvar, beta_max)
                    tot += np.array([loss.item(), rec.item(), kl.item()]) * len(xb)
                    n += len(xb)
            row.update({"val_loss": tot[0] / n, "val_rec": tot[1] / n, "val_kl": tot[2] / n})
            if ep % eval_every == 0 or ep in (1, epochs):
                lat = latent_report(model, X_val, device=device, seed=ep)
                row.update({"active_units": lat["active_units"], "corr_abs": lat["corr_abs"],
                            "erank": lat["erank"], "trustworthiness": lat["trustworthiness"]})
        row["time_s"] = time.time() - t0
        history.append(row)
        if verbose:
            msg = f"Epoch {ep:03d} | beta {beta:.2f} | train {row['train_loss']:.4f}"
            if "val_loss" in row:
                msg += f" | val {row['val_loss']:.4f} (rec {row['val_rec']:.4f}, kl {row['val_kl']:.4f})"
            if "active_units" in row:
                msg += f" | AU {row['active_units']} | eRank {row['erank']:.2f} | TW {row['trustworthiness']:.3f}"
            print(msg + f" | {row['time_s']:.1f}s")
    return model, pd.DataFrame(history)
