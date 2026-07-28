"""Plotting and result I/O. matplotlib is optional (imported lazily)."""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import List

import numpy as np


def save_results(outdir: str | Path, string_images: np.ndarray, fes_result: dict | None) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp_string = outdir / f".string_final.{uuid.uuid4().hex}.tmp.npy"
    try:
        np.save(tmp_string, string_images)
        os.replace(tmp_string, outdir / "string_final.npy")
    finally:
        tmp_string.unlink(missing_ok=True)
    if fes_result is not None:
        # persist arrays AND scalars (lambda, kT) as 0-d arrays — downstream TS/committor frame->s
        # projection must reuse the SAME path-CV lambda the PMF was built with.
        saveable = {}
        for k, v in fes_result.items():
            if isinstance(v, np.ndarray):
                saveable[k] = v
            elif isinstance(v, (int, float)):
                saveable[k] = np.asarray(v)
        from .fes import atomic_save_npz
        atomic_save_npz(outdir / "fes.npz", **saveable)


def forward_barrier(F_s: np.ndarray) -> float:
    """Global PMF maximum relative to the lowest reactant-side value preceding it."""
    F = np.asarray(F_s, float)
    i_peak = int(np.nanargmax(F))
    reactant_basin = float(np.nanmin(F[:i_peak + 1])) if i_peak > 0 else float(F[i_peak])
    return float(F[i_peak] - reactant_basin)


def plot_convergence(history: List, path: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    it = [d.iteration for d in history]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(it, [d.rms_cv for d in history], label="rms CV move")
    ax[0].plot(it, [d.perp_drift for d in history], label="perp drift")
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("CV units"); ax[0].legend(); ax[0].set_yscale("log")
    ax[1].plot(it, [d.arc_length for d in history])
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("string arc length")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pmf(fes_result: dict, path: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s, F = fes_result["s"], fes_result["F_s"]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    dF = fes_result.get("dF_s")
    if dF is not None and np.any(np.isfinite(dF)):
        ax.fill_between(s, F - dF, F + dF, alpha=0.25)
    ax.plot(s, F, "-o", ms=3)
    ax.set_xlabel("path progress  s"); ax.set_ylabel("free energy (kcal/mol)")
    barrier = forward_barrier(F)
    ax.set_title(f"PMF along the string  (barrier {barrier:.1f} kcal/mol)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_string_evolution(outdir: str | Path, path: str | Path) -> None:
    """Overlay saved string_iter_*.npy (2-CV only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    files = sorted(outdir.glob("string_iter_*.npy"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    n = len(files)
    for i, f in enumerate(files):
        img = np.load(f)
        if img.shape[1] != 2:
            return
        ax.plot(img[:, 0], img[:, 1], "-", color=plt.get_cmap("viridis")(i / max(n - 1, 1)), alpha=0.6)
    ax.set_xlabel("CV 0"); ax.set_ylabel("CV 1"); ax.set_title("string evolution")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_fes_2d(fes_result: dict, path: str | Path) -> None:
    if "F_z" not in fes_result:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gx, gy = fes_result["z_grid"]
    F = fes_result["F_z"]
    fig, ax = plt.subplots(figsize=(5, 4))
    c = ax.contourf(gx, gy, F.T, levels=25, cmap="viridis")
    fig.colorbar(c, label="free energy (kcal/mol)")
    ax.set_xlabel("CV 0"); ax.set_ylabel("CV 1"); ax.set_title("2D FES")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
