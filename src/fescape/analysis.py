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
        ax.fill_between(s, F - dF, F + dF, alpha=0.25, label="MBAR ±1 standard error (pointwise)")
        ax.legend(fontsize=8)
    ax.plot(s, F, "-o", ms=3)
    ax.set_xlabel("path progress  s"); ax.set_ylabel("free energy (kcal/mol)")
    n = int(np.count_nonzero(np.isfinite(F)))
    if n < 3:
        ax.set_title(f"Degenerate PMF: {n} populated bin(s); no barrier reported")
    else:
        barrier = forward_barrier(F)
        ax.set_title(f"PMF ({n} populated bins; barrier {barrier:.1f} kcal/mol)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_committor(result: dict, path: str | Path) -> None:
    """Pointwise shooting precision and configuration-weighted histogram, without TS certification."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points = result["per_point"]
    q = np.array([np.nan if p["pB"] is None else p["pB"] for p in points])
    ci = np.array([[np.nan if x is None else x for x in p["pB_ci95"]] for p in points])
    weights = np.array([p.get("weight", 1.) for p in points])
    finite = np.isfinite(q) & np.isfinite(ci).all(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    if finite.any():
        p = q[finite]
        axes[0].errorbar(np.flatnonzero(finite) + 1, p,
                        yerr=np.maximum(0., np.array([p - ci[finite, 0], ci[finite, 1] - p])),
                        fmt="o", ms=3, capsize=2)
        axes[1].hist(p, bins=np.linspace(0, 1, 11), weights=weights[finite]/weights[finite].sum())
    else:
        axes[0].text(.5, .5, "No committed trajectories", transform=axes[0].transAxes, ha="center")
    axes[0].axhline(.5, color="0.4", ls="--")
    axes[0].set(xlabel="Starting configuration", ylabel="qP (pointwise Wilson 95% interval)", ylim=(-.03, 1.03))
    axes[1].axvline(.5, color="0.4", ls="--")
    axes[1].set(xlabel="Estimated qP", ylabel="Configuration-weighted probability", xlim=(0, 1))
    censored = sum(p["n_uncommitted"] for p in points)
    fig.suptitle(f"Committor diagnostic — {censored} unresolved shots; histogram includes shot noise", fontsize=10)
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
    finite = np.isfinite(F)
    n = int(finite.sum())
    if n < 4 or np.count_nonzero(finite.any(axis=0)) < 2 or np.count_nonzero(finite.any(axis=1)) < 2:
        ax.text(.5, .5, f"2D FES not drawn: only {n} populated bins", transform=ax.transAxes, ha="center")
    else:
        c = ax.contourf(gx, gy, F.T, levels=25, cmap="viridis")
        if any(p.vertices.size for p in c.get_paths()):
            fig.colorbar(c, label="free energy (kcal/mol)")
        else:
            c.remove()
            ax.text(.5, .5, "2D FES not drawn:\npopulated bins do not form a contour",
                    transform=ax.transAxes, ha="center")
    ax.set_xlabel("CV 0"); ax.set_ylabel("CV 1"); ax.set_title("2D FES")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
