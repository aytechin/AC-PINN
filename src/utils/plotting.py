"""Plotting helpers for the AC-PINN experiments (headless-safe)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_loss_history(history: dict, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, v in history.items():
        if k == "epoch":
            continue
        ax.semilogy(history["epoch"], v, label=k, lw=1.3)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(fontsize=8)
    ax.set_title("Training loss history")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_field_comparison(x, y, pred, exact, titles, path, ncols=3):
    """Side-by-side pred/exact/error contour maps for a set of fields.

    x, y : 1D arrays of the (structured) grid coordinates.
    pred, exact : (N, F) arrays. titles: list of F field names.
    """
    F = pred.shape[1]
    nx, ny = len(np.unique(x)), len(np.unique(y))

    def reshape(a):
        return a.reshape(ny, nx)

    fig, axes = plt.subplots(F, 3, figsize=(11, 3.2 * F))
    if F == 1:
        axes = axes[None, :]
    for i in range(F):
        for j, (data, tag) in enumerate(
            [(pred[:, i], "PINN"), (exact[:, i], "exact"),
             (np.abs(pred[:, i] - exact[:, i]), "|error|")]
        ):
            ax = axes[i, j]
            im = ax.pcolormesh(reshape(x), reshape(y), reshape(data), shading="auto",
                               cmap="RdBu_r" if j < 2 else "viridis")
            ax.set_title(f"{titles[i]} ({tag})", fontsize=9)
            ax.set_aspect("equal")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_vs_time(times, errors, path, ylabel="relative L2 error"):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, series in errors.items():
        ax.plot(times, series, marker="o", ms=3, label=name)
    ax.set_xlabel("t")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.set_title("Error vs. time")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_eps_sweep(eps_values, curves, path):
    """Log-log curves of error metrics vs the AC parameter eps."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, series in curves.items():
        ax.loglog(eps_values, series, marker="o", label=name)
    ax.set_xlabel(r"artificial compressibility $\varepsilon$")
    ax.set_ylabel("error")
    ax.legend(fontsize=8)
    ax.set_title(r"Error vs. $\varepsilon$")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
