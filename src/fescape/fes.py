"""Free energy along the converged string.

Path collective variables (Branduardi s, zeta), umbrella sampling along the string, and the PMF via
MBAR (pymbar). A cheaper mean-force / thermodynamic-integration estimator is also provided.

Units: distance CVs in Angstrom, energies in kcal/mol. kT = kB * T with kB in kcal/mol/K.
"""
from __future__ import annotations

import os
import uuid
import warnings
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .cv import CVSet
from .engine_defaults import FES_KW, merged
from .engines.base import MDEngine
from .string import String

KB_KCAL = 0.0019872041  # Boltzmann constant, kcal/mol/K
_MBAR_DEVICE_CONFIGURED: str | None = None


def atomic_save_npz(path: Path, **arrays) -> None:
    """Write an .npz via a temporary file + rename, so a window file is either absent or complete.

    Array-job windows are killed by walltime often enough that a half-written window would otherwise be
    collected as if it were finished."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.npz")
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# --- path collective variables -----------------------------------------------------------------
def auto_lambda(string: String) -> float:
    seg = string.segment_lengths()
    d = float(np.mean(seg)) if len(seg) else 1.0
    return 1.0 / max(d, 1e-6) ** 2


def arc_labels(images: np.ndarray, cvset: CVSet) -> np.ndarray:
    """Normalized cumulative arc-length position (in [0,1]) of each image along the path, periodic-aware.
    These are the labels path_cv assigns to images and the s-coordinate the PMF is binned on, so segment
    boundaries and any index->s mapping must go through here rather than through image-index fractions."""
    images = np.asarray(images, float)
    M = images.shape[0]
    seg = np.sqrt(np.sum(cvset.diff(images[1:], images[:-1]) ** 2, axis=-1))   # (M-1,)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return cum / cum[-1] if cum[-1] > 0 else np.linspace(0.0, 1.0, M)


def path_cv(z: np.ndarray, images: np.ndarray, lam: float, cvset: CVSet
            ) -> Tuple[np.ndarray, np.ndarray]:
    """Branduardi path CVs. z: (...,nCV); images: (M,nCV). Returns (s in [0,1], zeta)."""
    z = np.asarray(z, float)
    M = images.shape[0]
    # periodic-aware squared distance to each image
    diffs = cvset.diff(z[..., None, :], images)         # (..., M, nCV)
    d2 = np.sum(diffs ** 2, axis=-1)                     # (..., M)
    d2_min = d2.min(axis=-1, keepdims=True)
    w = np.exp(-lam * (d2 - d2_min))                     # (..., M), stabilized
    # Image LABELS are normalized cumulative ARC LENGTH along the path, not the image index. With equally
    # spaced images the two coincide (t_k = k/(M-1)), so this reproduces the plain Branduardi form exactly.
    # They differ once image spacing is deliberately non-uniform — e.g. extra windows packed around a
    # barrier — and there the index labels would silently redefine the progress coordinate (and hence the
    # PMF) for a path whose geometry never changed.
    t = arc_labels(images, cvset)
    s = np.sum(t * w, axis=-1) / np.sum(w, axis=-1)
    # zeta = -(1/lam) log sum_k exp(-lam d2_k). Factoring out exp(-lam d2_min) for stability leaves the
    # d2_min offset, which must be added back or zeta loses that (configuration-dependent) term.
    zeta = d2_min[..., 0] - (1.0 / lam) * np.log(np.sum(w, axis=-1))
    return s, zeta


# --- umbrella sampling along the string --------------------------------------------------------
def window_steps_for(cfg: dict, i: int) -> int:
    """Production steps for window ``i``. ``fes.window_steps`` is the global default; the optional
    ``fes.window_steps_by_index`` map ({index: steps}) overrides individual windows, which is what lets a
    barrier region be sampled longer than a flat basin without re-running the whole path."""
    per = (cfg.get("window_steps_by_index") or {})
    return int(per.get(i, per.get(str(i), cfg["window_steps"])))


def planned_production_steps(cfg: dict, n_windows: int) -> int:
    """Total equilibration and production MD steps, including per-window overrides."""
    cfg = merged(FES_KW, cfg)
    return sum(int(cfg["window_equil_steps"]) + window_steps_for(cfg, i)
               for i in range(n_windows))


def window_force_for(cfg: dict, i: int, n_cv: int | None = None, *, default=None):
    """Resolve one window's positive scalar or per-CV force constants.

    ``window_force_by_index`` overrides the global ``window_force``. The optional
    ``default`` is the explicit ``k`` argument of the low-level sampling/MBAR API.
    With ``n_cv`` supplied, the result always has shape ``(n_cv,)``. Without it,
    return a scalar or 1D vector for protocol metadata. A 1D vector always means
    CV components, never window indices; per-window variation requires the map.
    """
    per = cfg.get("window_force_by_index") or {}
    fallback = cfg.get("window_force", FES_KW["window_force"]) if default is None else default
    value = per.get(i, per.get(str(i), fallback))
    force = np.asarray(value, dtype=float)
    if (force.ndim > 1 or force.size == 0 or not np.all(np.isfinite(force))
            or np.any(force <= 0)):
        raise ValueError(f"umbrella window {i} force must be a positive finite scalar or nCV vector")
    if n_cv is None:
        return float(force) if force.ndim == 0 else force.copy()
    if force.ndim == 0:
        return np.full(n_cv, float(force))
    if force.shape != (n_cv,):
        raise ValueError(
            f"umbrella window {i} force has shape {force.shape}; expected scalar or ({n_cv},) per-CV vector")
    return force.copy()


def window_force_table(cfg: dict, n_windows: int, n_cv: int, *, default=None) -> np.ndarray:
    """Return the unambiguous ``(n_windows, n_cv)`` restraint table for a path."""
    for key in cfg.get("window_force_by_index") or {}:
        if not 0 <= int(key) < n_windows:
            raise ValueError(f"window_force_by_index index {key} out of range for {n_windows} windows")
    return np.asarray([window_force_for(cfg, i, n_cv, default=default) for i in range(n_windows)])


def umbrella_bias_energy(z: np.ndarray, center: np.ndarray, force: np.ndarray, cvset: CVSet
                         ) -> np.ndarray:
    """Bias energy in kcal/mol, matching harmonic and cosine engine restraints."""
    dz = cvset.diff(z, center)
    torsion = np.asarray([cv.kind == "torsion" for cv in cvset.cvs])
    return np.sum(np.where(torsion, force * (1.0 - np.cos(dz)), 0.5 * force * dz ** 2), axis=-1)


def sampling_strides(cfg: dict, n_steps: int, recording: bool) -> Tuple[int, int, int]:
    """Resolve independent MBAR, coordinate, and energy event intervals."""
    record_stride = int(cfg.get("record_stride", 0) or 0) if recording else 0
    energy_stride = int(cfg.get("energy_stride", 0) or 0) if recording else 0
    raw_sample = cfg.get("sample_stride")
    # None preserves legacy behavior: recorded runs sample with each frame, while unrecorded runs cap the
    # CV series at roughly 2000 samples/window.
    sample_stride = (record_stride if raw_sample is None and record_stride > 0
                     else max(1, n_steps // 2000) if raw_sample is None
                     else int(raw_sample))
    return sample_stride, record_stride, energy_stride


def run_umbrella(engine: MDEngine, cvset: CVSet, string: String, k, fes_kw: dict | None = None,
                 init_states: Optional[List[object]] = None, logger=print, recorder=None,
                 windows: Optional[Sequence[int]] = None, window_dir: Optional[str] = None
                 ) -> List[Optional[np.ndarray]]:
    """Sample umbrella windows. Returns a length-M list; entries not sampled in this call are ``None``.

    ``windows`` restricts this process to a subset of window indices — the windows are statistically
    independent given their seed states, so one process per window (a scheduler array job) is equivalent to
    the serial loop and is the only way to buy real sampling under a wall-clock cap. ``window_dir`` writes
    each finished window to its own ``window_<i>.npz`` so a later ``collect`` step can run one MBAR solve
    over the union.

    ``sample_stride`` controls the MBAR CV series independently of coordinate ``record_stride``.
    ``energy_stride`` is default-off because an OpenMM energy read evaluates the MLIP one extra time."""
    cfg = merged(FES_KW, fes_kw)
    rec_stride = int(cfg.get("record_stride", 0) or 0)
    recording = recorder is not None and rec_stride > 0
    M = len(string.images)
    forces = window_force_table(cfg, M, len(cvset), default=k)
    todo = list(range(M)) if windows is None else [int(w) for w in windows]
    bad = [w for w in todo if not 0 <= w < M]
    if bad:
        raise ValueError(f"window index {bad} out of range for a {M}-window path")
    if window_dir:
        Path(window_dir).mkdir(parents=True, exist_ok=True)
    samples: List[Optional[np.ndarray]] = [None] * M
    for i in todo:
        center = string.images[i]
        if init_states:
            engine.load_state(init_states[i])
        engine.set_restraints(center, forces[i])
        engine.thermalize(20240601 + i)
        if cfg["window_equil_steps"] > 0:
            engine.run(cfg["window_equil_steps"])
        n_steps = window_steps_for(cfg, i)
        sample_stride, record_stride, energy_stride = sampling_strides(cfg, n_steps, recording)
        zs = []
        steps_done = 0
        next_sample = min(sample_stride, n_steps)
        next_record = min(record_stride, n_steps) if record_stride > 0 else None
        next_energy = min(energy_stride, n_steps) if energy_stride > 0 else None
        while steps_done < n_steps:
            target = min(x for x in (next_sample, next_record, next_energy) if x is not None)
            chunk = target - steps_done
            engine.run(chunk)
            steps_done = target
            due_sample = next_sample == target
            due_record = next_record == target
            due_energy = next_energy == target
            snapshot = engine.record_observables(include_energy=due_energy)
            if due_sample:
                zs.append(np.asarray(snapshot["cv"], float))
                next_sample = None if target == n_steps else min(target + sample_stride, n_steps)
            if recording and (due_record or due_energy):
                recorder.record_snapshot(snapshot, window=i, step=steps_done,
                                         record_frame=due_record, record_energy=due_energy)
            if due_record:
                next_record = None if target == n_steps else min(target + record_stride, n_steps)
            if due_energy:
                next_energy = None if target == n_steps else min(target + energy_stride, n_steps)
        samples[i] = np.asarray(zs)
        if window_dir:
            from .parallel import window_sampling_fingerprint
            atomic_save_npz(Path(window_dir) / f"window_{i:04d}.npz",
                            samples=samples[i], center=np.asarray(center, float),
                            n_steps=np.asarray(n_steps), force_constants=forces[i],
                            sampling_fingerprint=np.asarray(window_sampling_fingerprint(
                                {**cfg, "window_force": k}, i)))
        logger(f"[umbrella {i:3d}] center={np.round(center,3)} nsamp={len(zs)} steps={n_steps}")
    return samples


def collect_window_samples(window_dir: str, n_windows: int) -> List[np.ndarray]:
    """Load every per-window sample file written by ``run_umbrella(window_dir=...)``.

    Missing windows are a hard error: MBAR over a path with a hole silently reports the largest sampled
    shoulder as the barrier instead of the real one."""
    out, missing = [], []
    for i in range(n_windows):
        p = Path(window_dir) / f"window_{i:04d}.npz"
        if not p.exists():
            missing.append(i)
            continue
        out.append(np.asarray(np.load(p)["samples"], float))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {n_windows} umbrella windows have no samples in {window_dir} "
            f"(missing indices {missing[:12]}{'...' if len(missing) > 12 else ''}). Re-run those windows "
            "before collecting; a gap in the path makes the reported barrier meaningless.")
    return out


# --- PMF via MBAR ------------------------------------------------------------------------------
def _configure_mbar_device(device: str) -> None:
    """Point pymbar's JAX backend at the requested device, BEFORE ``from pymbar import FES`` triggers the
    jax import (env is only read at jax init). ``auto`` (default) => CPU; ``gpu`` => GPU; ``cpu`` => CPU.

    Why auto = CPU: the MBAR system (K windows x N samples) is small and CPU-solves in seconds, while a
    JAX/cuSolver GPU solve is FRAGILE on exactly the nodes fescape runs on — an old CUDA driver that forces
    OpenMM onto OpenCL (CUDA_ERROR_UNSUPPORTED_PTX_VERSION) also makes jax's cuSolver crash mid-solve
    (gpusolverDnCreate failed), which would throw away a whole run at the final MBAR. CPU has no VRAM
    contention with the resident MLIP either. Use ``gpu`` explicitly only on a node with a known-good CUDA
    stack and a large window set. Either way XLA preallocation is OFF (it otherwise grabs ~75 % of VRAM)."""
    import os
    import sys
    global _MBAR_DEVICE_CONFIGURED
    dev = str(device or "auto").lower()
    if dev not in ("auto", "gpu", "cpu"):
        raise ValueError(f"fes.mbar_device {device!r} must be 'auto', 'gpu', or 'cpu'")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # honour an explicit outer override
    if dev in ("cpu", "auto"):                # auto -> CPU: robust; the GPU solve crashes on OpenCL-fallback nodes
        os.environ["JAX_PLATFORM_NAME"] = "cpu"
    else:                                     # explicit gpu opt-in
        os.environ.pop("JAX_PLATFORM_NAME", None)
    # A second MBAR call necessarily sees JAX already imported. Warn only when this process did not
    # previously request the same device through FEScape; repeating the same solve is not a pre-import
    # configuration error.
    if "jax" in sys.modules and _MBAR_DEVICE_CONFIGURED != dev:
        warnings.warn(
            f"jax was imported before the MBAR device was set to {dev!r}; the device / no-preallocate "
            "setting may not take effect this process. Set fes.mbar_device before the first MBAR call.",
            stacklevel=2)
    _MBAR_DEVICE_CONFIGURED = dev


def fes_mbar(samples: List[np.ndarray], centers: np.ndarray, k, cvset: CVSet,
             fes_kw: dict | None = None, lam: float | None = None) -> dict:
    """PMF(s) (and 2D F(z) if nCV==2) from umbrella samples via pymbar.

    ``k`` is the global scalar or per-CV default. Per-window overrides from
    ``fes_kw.window_force_by_index`` are identical to those used by run_umbrella.
    """
    cfg = merged(FES_KW, fes_kw)
    _configure_mbar_device(cfg["mbar_device"])   # set JAX/XLA env BEFORE pymbar imports jax
    try:
        from pymbar import FES, timeseries
    except Exception as exc:  # pragma: no cover - exercised only without pymbar
        raise ImportError("fes_mbar requires pymbar (pip install pymbar)") from exc

    centers = np.asarray(centers, float)
    z_n, u_kn, N_k, forces, kT, series_diag = _prepare_umbrella_mbar(
        samples, centers, k, cvset, cfg, timeseries)
    N = z_n.shape[0]

    lam = lam if lam is not None else (cfg["pcv_lambda"] or auto_lambda(String(centers, cvset.periods)))
    s_n, _ = path_cv(z_n, centers, lam, cvset)

    fes = FES(u_kn, N_k, verbose=False)
    mbar = fes.get_mbar()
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
    out = {
        "s": centers_s, "F_s": F_s, "dF_s": dF_s, "lambda": lam, "kT": kT,
        "populated_s": pop,
        **_mbar_diagnostics(mbar, len(N_k)),
        "window_force_constants": forces,
        **series_diag,
    }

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
            # Numeric 2xN array rather than a tuple so analysis.save_results persists the CV axes with F_z.
            out["z_grid"] = np.stack([gx, gy], axis=0)
        except Exception as exc:
            # 2D FES is a best-effort extra; surface the reason rather than hide it.
            warnings.warn(f"2D FES histogram failed, returning 1D PMF only: {exc}")
    return out


def analyze_fes_blocks(samples: List[np.ndarray], centers: np.ndarray, k, cvset: CVSet,
                       fes_kw: dict | None = None, lam: float | None = None,
                       segment_bounds: Optional[List[int]] = None) -> dict:
    """Diagnose PMF drift using equal chronological portions of each stationary window.

    ``convergence_blocks`` is 0 (disabled) or at least 2. Every block uses the existing MBAR estimator,
    identical path projection/bin grid and physical sampling parameters. A block is marked valid only
    if it passes the same sample-count, overlap, coverage and barrier-location checks as production,
    including each declared reaction segment when ``segment_bounds`` is supplied. Thresholds are not
    reduced for the shorter blocks. ``block_raw_barriers`` retains finite estimates
    for diagnosis, but ``block_barriers`` is NaN for unsupported blocks. Both use forward_barrier along
    the configured increasing-s direction, not the total PMF range.

    ``block_F_s`` is aligned at the first bin populated in *every* requested block. If no such bin exists,
    the estimator's individual offsets remain and ``block_reference_available`` is false. Source-row
    start/stop indices are per window (stop exclusive); block fractions need not represent equal elapsed
    time across windows of different lengths. Strings in ``block_failure_messages`` are NumPy Unicode
    arrays, so all diagnostics can be saved in an npz without pickle.

    These chronological blocks diagnose drift and loss of support. They neither establish statistical
    independence nor certify convergence, and no confidence interval is inferred from a few blocks.
    """
    cfg = merged(FES_KW, fes_kw)
    n_blocks = cfg.get("convergence_blocks", 0)
    if isinstance(n_blocks, (bool, np.bool_)) or not isinstance(n_blocks, (int, np.integer)):
        raise ValueError("fes.convergence_blocks must be 0 or an integer >= 2")
    if n_blocks == 0:
        return {}
    if n_blocks < 2:
        raise ValueError("fes.convergence_blocks must be 0 or an integer >= 2")
    from .analysis import forward_barrier
    from .fe_core import _validate_fes_acceptance

    K, n_bins = len(samples), int(cfg["n_bins_s"])
    centers = np.asarray(centers, float)
    if K == 0 or centers.shape != (K, len(cvset)) or not np.all(np.isfinite(centers)):
        raise ValueError("block analysis needs finite centers for every sampled window and CV")
    raw_samples = [np.asarray(raw, float) for raw in samples]
    for i, raw in enumerate(raw_samples):
        if raw.ndim != 2 or raw.shape[1] != len(cvset):
            raise ValueError(f"umbrella window {i} samples must have shape (n,{len(cvset)})")
    string = String(centers, cvset.periods)
    lam = float(lam if lam is not None else (cfg.get("pcv_lambda") or auto_lambda(string)))
    if not np.isfinite(lam) or lam <= 0 or n_bins < 1:
        raise ValueError("block analysis needs a positive path-CV lambda and number of bins")
    # Pin all estimator calls to one grid and projection; each block's original chronological rows
    # still go through the same production decorrelation/equilibration analysis inside fes_mbar.
    block_cfg = {**cfg, "convergence_blocks": 0}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    s_grid = 0.5 * (edges[:-1] + edges[1:])
    counts = np.asarray([[len(part) for part in np.array_split(raw, n_blocks)]
                         for raw in raw_samples], int).T
    stops = np.cumsum(counts, axis=0)
    starts = stops - counts
    curves = np.full((n_blocks, n_bins), np.nan)
    raw_barriers = np.full(n_blocks, np.nan)
    barriers = np.full(n_blocks, np.nan)
    retained = np.full((n_blocks, K), -1, int)
    overlaps = np.full((n_blocks, max(K - 1, 0)), np.nan)
    valid = np.zeros(n_blocks, bool)
    failures = []
    for b in range(n_blocks):
        block = [raw[starts[b, i]:stops[b, i]] for i, raw in enumerate(raw_samples)]
        try:
            estimate = fes_mbar(block, centers, k, cvset, fes_kw=block_cfg, lam=lam)
            F, s = np.asarray(estimate["F_s"], float), np.asarray(estimate["s"], float)
            if (F.shape != (n_bins,) or s.shape != s_grid.shape
                    or not np.allclose(s, s_grid, rtol=0, atol=1e-12)):
                raise ValueError("block estimator did not return the common PMF bin grid")
            curves[b] = F
            n_eff = np.asarray(estimate.get("n_samples_uncorrelated", []), int)
            adjacent = np.asarray(estimate.get("adjacent_overlap", []), float)
            if n_eff.shape == (K,):
                retained[b] = n_eff
            if adjacent.shape == (max(K - 1, 0),):
                overlaps[b] = adjacent
            if np.any(np.isinf(F)) or not np.any(np.isfinite(F)):
                raise ValueError("block PMF contains infinite values or has no finite bins")
            raw_barriers[b] = forward_barrier(F)
            _validate_fes_acceptance(estimate, string, cvset, cfg,
                                     segment_bounds=segment_bounds, label=f"block {b + 1}")
            valid[b] = True
            barriers[b] = raw_barriers[b]
            failures.append("")
        except Exception as exc:
            failures.append(f"{type(exc).__name__}: {exc}")

    common = np.flatnonzero(np.all(np.isfinite(curves), axis=0))
    reference = int(common[0]) if len(common) else -1
    offsets = np.full(n_blocks, np.nan)
    if reference >= 0:
        offsets = curves[:, reference].copy()
        curves -= offsets[:, None]
    return {
        "block_s": s_grid, "block_F_s": curves,
        "block_barriers": barriers, "block_raw_barriers": raw_barriers,
        "block_n_samples": counts, "block_n_samples_uncorrelated": retained,
        "block_start_indices": starts, "block_stop_indices": stops,
        "block_adjacent_overlap": overlaps, "block_valid": valid,
        "block_failure_messages": np.asarray(failures, dtype=str),
        "block_reference_available": reference >= 0, "block_reference_index": reference,
        "block_reference_s": float(s_grid[reference]) if reference >= 0 else float("nan"),
        "block_reference_offsets": offsets,
    }


def reweight_umbrella_samples(samples: List[np.ndarray], centers: np.ndarray, k, cvset: CVSet,
                              fes_kw: dict | None = None) -> dict:
    """Unbiased configurational weights for stationary umbrella recordings, via PyMBAR.

    Supply the CV rows of the *coordinate recordings* in their original order, grouped by window.
    Each returned ``cv[n]`` is exactly ``samples[sample_windows[n]][sample_indices[n]]``;
    equilibration removal and subsampling never lose that mapping. Do not apply these weights to a
    different CV/frame stream (``sample_stride`` and ``record_stride`` may differ).

    All windows must have samples and share the same physical Hamiltonian and thermodynamic state,
    differing only by the known umbrella biases. The original positive ``temperature_K`` must be
    explicitly supplied in ``fes_kw`` and ``k`` must be known. Common physical energy terms cancel
    in MBAR, leaving the harmonic/cosine biases and an unsampled zero-bias target. ``weights`` are
    PyMBAR's normalized target ``W_nk`` column, not weights for individual committor shot outcomes.

    ``N_k`` and overlap/effective-sample diagnostics describe the sampled windows; the unbiased target
    has ``target_effective_samples``. Bias-energy decorrelation and weight ESS do not establish
    equilibration of every molecular degree of freedom or coverage outside the sampled region.
    """
    if fes_kw is None or fes_kw.get("temperature_K") is None:
        raise ValueError("reweight_umbrella_samples requires the recorded temperature_K")
    if k is None:
        raise ValueError("reweight_umbrella_samples requires the recorded umbrella force constants")
    cfg = merged(FES_KW, fes_kw)
    _configure_mbar_device(cfg["mbar_device"])
    try:
        from pymbar import MBAR, timeseries
    except Exception as exc:  # pragma: no cover - exercised only without pymbar
        raise ImportError("reweight_umbrella_samples requires pymbar (pip install pymbar)") from exc

    z_n, u_kn, N_k, forces, kT, series_diag = _prepare_umbrella_mbar(
        samples, centers, k, cvset, cfg, timeseries)
    # N_k=0 is the documented PyMBAR API for an unsampled thermodynamic state. The common physical
    # reduced potential was removed from *all* rows, so the unbiased target has zero remaining bias.
    mbar = MBAR(np.vstack([u_kn, np.zeros(len(z_n))]), np.append(N_k, 0), verbose=False)
    weights = np.asarray(mbar.W_nk[:, -1], float)
    if (not np.all(np.isfinite(weights)) or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0)):
        raise RuntimeError("MBAR returned invalid normalized configurational weights")
    return {
        "cv": z_n, "weights": weights, "N_k": N_k, "kT": kT,
        "window_force_constants": forces,
        **series_diag,
        **_mbar_diagnostics(mbar, len(N_k)),
    }


def _prepare_umbrella_mbar(samples, centers, k, cvset, cfg, timeseries):
    """Shared validation, original-row selection, and exact reduced umbrella energies."""
    temperature = cfg["temperature_K"]
    if (temperature is None or not np.isscalar(temperature)
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("umbrella temperature_K must be positive and finite")
    kT = KB_KCAL * temperature
    K = len(samples)
    centers = np.asarray(centers, float)
    if K == 0 or len(cvset) == 0:
        raise ValueError("umbrella reweighting requires at least one window and one CV")
    if centers.shape != (K, len(cvset)):
        raise ValueError(f"centers must have shape ({K}, {len(cvset)}), got {centers.shape}")
    if not np.all(np.isfinite(centers)):
        raise ValueError("umbrella centers must be finite")
    forces = window_force_table(cfg, K, len(cvset), default=k)
    samples, series_diag = _decorrelate_umbrella_samples(
        samples, centers, forces, cvset, cfg, timeseries)
    z_n = np.concatenate(samples, axis=0)
    N_k = np.asarray([len(s) for s in samples], int)
    # This is also the engine's bias: harmonic distance/distance_difference and cosine torsions,
    # including per-window/per-CV force overrides. No physical-energy evaluations are needed.
    u_kn = np.asarray([umbrella_bias_energy(z_n, centers[i], forces[i], cvset) / kT
                       for i in range(K)])
    if not np.all(np.isfinite(u_kn)):
        raise ValueError("umbrella reduced bias energies must be finite")
    return z_n, u_kn, N_k, forces, kT, series_diag


def _mbar_diagnostics(mbar, n_windows):
    """Keep sampled-window diagnostics identical with or without an unsampled target."""
    overlap = mbar.compute_overlap()
    scalar = np.real_if_close(np.asarray(overlap["scalar"]))
    if np.iscomplexobj(scalar):
        raise RuntimeError(f"MBAR overlap scalar is not real ({complex(scalar)}); "
                           "the overlap eigen-decomposition is unreliable")
    scalar = float(scalar)
    if not np.isfinite(scalar) or (not 0 <= scalar <= 1 and
                                  not np.isclose(scalar, np.clip(scalar, 0, 1), rtol=0,
                                                 atol=np.finfo(float).eps)):
        raise RuntimeError(f"MBAR overlap scalar is outside [0, 1] ({scalar})")
    matrix = np.asarray(overlap["matrix"], float)[:n_windows, :n_windows]
    neff = np.asarray(mbar.compute_effective_sample_number(), float)
    out = {
        "overlap_matrix": matrix,
        "adjacent_overlap": np.minimum(np.diag(matrix, 1), np.diag(matrix, -1)),
        "overlap_scalar": scalar,
        "mbar_effective_samples": neff[:n_windows],
    }
    if len(neff) > n_windows:
        out["target_effective_samples"] = float(neff[n_windows])
    return out


def _decorrelate_umbrella_samples(samples, centers, forces, cvset, cfg, timeseries):
    """Discard transient/correlated samples and retain exact original per-window row indices."""
    clean, t0s, gs, neffs, n_raw, n_kept = [], [], [], [], [], []
    sample_indices, sample_windows = [], []
    for i, raw in enumerate(samples):
        z = np.asarray(raw, float)
        if z.ndim != 2 or z.shape[1] != len(cvset) or len(z) == 0:
            raise ValueError(
                f"umbrella window {i} samples must have shape (n,{len(cvset)}) with n>0, got {z.shape}")
        if not np.all(np.isfinite(z)):
            raise RuntimeError(f"umbrella window {i} contains non-finite CV samples")
        n_raw.append(len(z))
        if not cfg.get("decorrelate", True) or len(z) < 3:
            t0, g, indices = 0, 1.0, np.arange(len(z), dtype=int)
        else:
            observable = umbrella_bias_energy(z, centers[i], forces[i], cvset)
            if float(np.ptp(observable)) <= np.finfo(float).eps:
                t0, g, indices = 0, 1.0, np.arange(len(z), dtype=int)
            else:
                nskip = max(1, len(z) // 100)
                t0, g, _ = timeseries.detect_equilibration(
                    observable, fast=True, nskip=nskip)
                t0, g = int(t0), float(g)
                indices = np.asarray(timeseries.subsample_correlated_data(
                    observable[t0:], g=g, fast=True), dtype=int)
        original_indices = t0 + indices
        kept = z[original_indices]
        if len(kept) == 0:
            raise RuntimeError(
                f"umbrella window {i} has no samples after equilibration/correlation analysis")
        clean.append(kept)
        t0s.append(t0)
        gs.append(g)
        neffs.append(float((len(z) - t0) / max(g, 1.0)))
        n_kept.append(len(kept))
        sample_indices.append(original_indices)
        sample_windows.append(np.full(len(kept), i, int))
    return clean, {
        "sample_indices": np.concatenate(sample_indices),
        "sample_windows": np.concatenate(sample_windows),
        "timeseries_t0": np.asarray(t0s, int),
        "timeseries_g": np.asarray(gs, float),
        "timeseries_neff": np.asarray(neffs, float),
        "n_samples_raw": np.asarray(n_raw, int),
        "n_samples_uncorrelated": np.asarray(n_kept, int),
    }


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
