"""Free energy along the converged string.

Path collective variables (Branduardi s, zeta), umbrella sampling along the string, and the PMF via
MBAR (pymbar). A cheaper mean-force / thermodynamic-integration estimator is also provided.

Units: distance CVs in Angstrom, energies in kcal/mol. kT = kB * T with kB in kcal/mol/K.
"""
from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

import numpy as np

from .cv import CVSet
from .engine_defaults import FES_KW, merged
from .engines.base import MDEngine
from .string import String

KB_KCAL = 0.0019872041  # Boltzmann constant, kcal/mol/K


# --- path collective variables -----------------------------------------------------------------
def auto_lambda(string: String) -> float:
    seg = string.segment_lengths()
    d = float(np.mean(seg)) if len(seg) else 1.0
    return 1.0 / max(d, 1e-6) ** 2


def path_cv(z: np.ndarray, images: np.ndarray, lam: float, cvset: CVSet
            ) -> Tuple[np.ndarray, np.ndarray]:
    """Branduardi path CVs. z: (...,nCV); images: (M,nCV). Returns (s in [0,1], zeta)."""
    z = np.asarray(z, float)
    M = images.shape[0]
    # periodic-aware squared distance to each image
    diffs = cvset.diff(z[..., None, :], images)         # (..., M, nCV)
    d2 = np.sum(diffs ** 2, axis=-1)                     # (..., M)
    d2 = d2 - d2.min(axis=-1, keepdims=True)             # stabilize exp
    w = np.exp(-lam * d2)                                # (..., M)
    ks = np.arange(M)
    s = np.sum(ks * w, axis=-1) / np.sum(w, axis=-1) / (M - 1)
    zeta = -(1.0 / lam) * np.log(np.sum(w, axis=-1))
    return s, zeta


# --- umbrella sampling along the string --------------------------------------------------------
def run_umbrella(engine: MDEngine, cvset: CVSet, string: String, k, fes_kw: dict | None = None,
                 init_states: Optional[List[object]] = None, logger=print, recorder=None
                 ) -> List[np.ndarray]:
    """Sample each image as an umbrella window. Returns a list (length M) of CV-sample arrays.

    If ``recorder`` is given and ``fes_kw['record_stride'] > 0``, every ``record_stride`` steps the
    recorder also stores the energy + CV + coordinates (for TS extraction and committor shooting points);
    the CV-sampling stride is then aligned to ``record_stride`` so each stop yields one recorded frame."""
    cfg = merged(FES_KW, fes_kw)
    rec_stride = int(cfg.get("record_stride", 0) or 0)
    recording = recorder is not None and rec_stride > 0
    samples: List[np.ndarray] = []
    for i, center in enumerate(string.images):
        if init_states:
            engine.load_state(init_states[i])
        engine.set_restraints(center, k)
        engine.thermalize(20240601 + i)
        if cfg["window_equil_steps"] > 0:
            engine.run(cfg["window_equil_steps"])
        stride = rec_stride if recording else max(1, cfg["window_steps"] // 2000)  # ~2000 samples/window cap
        zs = []
        steps_done = 0
        while steps_done < cfg["window_steps"]:
            engine.run(stride)
            steps_done += stride
            zs.append(engine.cv())
            if recording:
                recorder.record(engine, window=i)
        samples.append(np.asarray(zs))
        logger(f"[umbrella {i:3d}] center={np.round(center,3)} nsamp={len(zs)}")
    return samples


# --- PMF via MBAR ------------------------------------------------------------------------------
def _configure_mbar_device(device: str) -> None:
    """Point pymbar's JAX backend at the requested device, BEFORE ``from pymbar import FES`` triggers the
    jax import (env is only read at jax init). ``auto``/``gpu`` keep MBAR on the GPU (fast); ``cpu`` forces
    the CPU. Either way XLA's default preallocation is turned OFF: on the GPU it otherwise grabs ~75 % of
    VRAM on first use and OOMs against the resident MLIP (torch), which is what forced the v1 fallback. The
    MBAR system (K windows x N samples) is small, so on-demand allocation is ample."""
    import os
    import sys
    dev = str(device or "auto").lower()
    if dev not in ("auto", "gpu", "cpu"):
        raise ValueError(f"fes.mbar_device {device!r} must be 'auto', 'gpu', or 'cpu'")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # honour an explicit outer override
    if dev == "cpu":
        os.environ["JAX_PLATFORM_NAME"] = "cpu"
    else:                                     # gpu / auto: let jax pick the GPU (auto falls back to CPU itself)
        os.environ.pop("JAX_PLATFORM_NAME", None)
    if "jax" in sys.modules:
        warnings.warn(
            f"jax was imported before the MBAR device was set to {dev!r}; the device / no-preallocate "
            "setting may not take effect this process. Set fes.mbar_device before the first MBAR call.",
            stacklevel=2)


def fes_mbar(samples: List[np.ndarray], centers: np.ndarray, k, cvset: CVSet,
             fes_kw: dict | None = None, lam: float | None = None) -> dict:
    """PMF(s) (and 2D F(z) if nCV==2) from umbrella samples via pymbar.

    samples[k]: (n_k, nCV) CV samples from window k restrained at centers[k] with force k (per CV)."""
    cfg = merged(FES_KW, fes_kw)
    _configure_mbar_device(cfg["mbar_device"])   # set JAX/XLA env BEFORE pymbar imports jax
    try:
        from pymbar import FES
    except Exception as exc:  # pragma: no cover - exercised only without pymbar
        raise ImportError("fes_mbar requires pymbar (pip install pymbar)") from exc

    kT = KB_KCAL * cfg["temperature_K"]
    K = len(samples)
    centers = np.asarray(centers, float)
    k_arr = np.full(len(cvset), float(k)) if np.isscalar(k) else np.asarray(k, float)

    z_n = np.concatenate(samples, axis=0)               # (N, nCV)
    N_k = np.array([len(s) for s in samples])
    N = z_n.shape[0]

    # reduced bias of every sample in every window. This MUST match the restraint energy actually
    # applied by the engine (engines/openmm_nnpmm.py): distance / distance_difference use a harmonic
    # 0.5 k (z-c)^2, but a torsion is restrained periodic-safely as k (1-cos(z-c)) — using the harmonic
    # form for torsion biases would mis-weight every angular window. Branch per CV kind.
    is_torsion = np.array([c.kind == "torsion" for c in cvset.cvs])
    u_kn = np.zeros((K, N))
    for kk in range(K):
        dz = cvset.diff(z_n, centers[kk])               # (N, nCV), periodic-aware (torsion wrapped)
        bias = np.where(is_torsion, k_arr * (1.0 - np.cos(dz)), 0.5 * k_arr * dz ** 2)
        u_kn[kk] = np.sum(bias, axis=1) / kT

    lam = lam if lam is not None else (cfg["pcv_lambda"] or auto_lambda(String(centers, cvset.periods)))
    s_n, _ = path_cv(z_n, centers, lam, cvset)

    fes = FES(u_kn, N_k, verbose=False)
    u_n = np.zeros(N)  # unbiased reference state
    edges = np.linspace(0.0, 1.0, cfg["n_bins_s"] + 1)
    fes.generate_fes(u_n, s_n, fes_type="histogram", histogram_parameters={"bin_edges": edges})
    centers_s = 0.5 * (edges[:-1] + edges[1:])
    # Query F only at POPULATED s-bins. pymbar's histogram get_fes raises KeyError for any bin that holds
    # no samples; if the path-CV projection leaves a gap (an s-bin with no umbrella samples) the whole PMF
    # would crash. Unsampled s-bins -> NaN (barrier = nanmax-nanmin over the sampled path).
    pop = np.histogram(s_n, bins=edges)[0] > 0
    F_s = np.full(len(centers_s), np.nan)
    dF_s = np.full(len(centers_s), np.nan)
    res = fes.get_fes(centers_s[pop], reference_point="from-lowest", uncertainty_method="analytical")
    F_s[pop] = res["f_i"] * kT
    dF_s[pop] = res.get("df_i", np.zeros_like(res["f_i"])) * kT
    out = {"s": centers_s, "F_s": F_s, "dF_s": dF_s, "lambda": lam, "kT": kT}

    if len(cvset) == 2:  # also a 2D FES in CV space
        try:
            fes2 = FES(u_kn, N_k, verbose=False)
            lo = z_n.min(axis=0); hi = z_n.max(axis=0)
            ex = 0.05 * (hi - lo + 1e-9)
            ed = [np.linspace(lo[d] - ex[d], hi[d] + ex[d], 41) for d in range(2)]
            fes2.generate_fes(u_n, z_n, fes_type="histogram", histogram_parameters={"bin_edges": ed})
            gx = 0.5 * (ed[0][:-1] + ed[0][1:]); gy = 0.5 * (ed[1][:-1] + ed[1][1:])
            # Query F only at POPULATED bins: pymbar's histogram get_fes raises KeyError for a bin that
            # holds no samples, and a reaction path fills only a diagonal band of the (CV1,CV2) grid — the
            # corners are empty. Build the full grid with NaN for unsampled bins.
            counts, _ = np.histogramdd(z_n, bins=ed)
            ii, jj = np.where(counts > 0)
            r2 = fes2.get_fes(np.column_stack([gx[ii], gy[jj]]), reference_point="from-lowest")
            Fz = np.full((len(gx), len(gy)), np.nan)
            Fz[ii, jj] = r2["f_i"] * kT
            out["F_z"] = Fz
            out["z_grid"] = (gx, gy)
        except Exception as exc:
            # 2D FES is a best-effort extra; surface the reason rather than hide it.
            warnings.warn(f"2D FES histogram failed, returning 1D PMF only: {exc}")
    return out


# --- mean-force / TI along the string (secondary) ----------------------------------------------
def fes_meanforce(string: String, mean_cv: np.ndarray, k, cvset: CVSet,
                  temperature_K: float = 300.0) -> dict:
    """PMF(s) by integrating the restraint mean force along the path.

    mean_cv[i] = average CV vector under the restraint at image i; the restraint mean force
    f_i = k (center_i - mean_cv_i) approximates -dF/dz at image i. Integrate f.tangent along arc."""
    centers = string.images
    k_arr = np.full(len(cvset), float(k)) if np.isscalar(k) else np.asarray(k, float)
    force = k_arr * cvset.diff(centers, np.asarray(mean_cv, float))  # (M,nCV) = -dF/dz estimate
    tan = string.tangents()
    seg = np.concatenate([[0.0], string.segment_lengths()])
    arc = np.cumsum(seg)
    grad_s = np.sum(force * tan, axis=1)                  # projection of (-dF/dz) on tangent
    # F(arc) = -∫ (force·tangent) d(arc)
    F = -np.concatenate([[0.0], np.cumsum(0.5 * (grad_s[1:] + grad_s[:-1]) * np.diff(arc))])
    F = F - F.min()
    s = arc / arc[-1] if arc[-1] > 0 else arc
    return {"s": s, "F_s": F, "arc": arc}
