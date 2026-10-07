"""Shared free-energy back end for the `string` and `umbrella` methods.

Both methods end the same way: umbrella-sample a set of windows (sampling CVs at ``sample_stride`` and
recording structures at ``record_stride``), build the PMF with MBAR, and extract the TS structure(s).
``string`` optimizes the window path first (SMwST); ``umbrella`` takes a fixed user-defined path. This
module owns the common tail so the two stages differ only in how they produce the window string.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


def _write_engine_provenance(engine, out: Path) -> None:
    """Persist the resolved physical model and installed library identities when available."""
    provenance = getattr(engine, "provenance", None)
    if callable(provenance):
        from .parallel import _atomic_write_json
        _atomic_write_json(Path(out) / "engine.json", provenance())


def run_production_fes(cfg: dict, outdir, cvset, string, engine, init_states,
                       do_fes: bool, logger=print, label: str = "production",
                       segment_bounds: Optional[List[int]] = None) -> dict:
    """Umbrella-sample `string` (recording), build the MBAR PMF, extract TS structure(s), save artifacts.

    Returns {fes, recording, ts, barrier_kcal}."""
    from fescape import fes as fesmod, analysis
    from fescape.recorder import TrajectoryRecorder

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    _write_engine_provenance(engine, out)
    result = {"fes": None, "recording": None, "ts": [], "barrier_kcal": None}

    if not do_fes:
        analysis.save_results(out, string.images, None)
        return result

    wf = cfg["fes"]["window_force"]
    total = fesmod.planned_production_steps(cfg["fes"], len(string.images))
    dt = float(cfg["engine"]["timestep_fs"])
    logger(f"[{label}] plan: {len(string.images)} windows (equilibration + production) = "
           f"{total:,} MD steps (~{total * dt / 1e6:.2f} ns at {dt:g} fs)")
    rec_stride = int(cfg["fes"].get("record_stride", 0) or 0)
    recorder = None
    if rec_stride > 0:
        n_atoms = int(np.asarray(engine.get_positions()).shape[0])
        dt_ps = float(cfg["engine"].get("timestep_fs", 1.0)) / 1000.0
        recorder = TrajectoryRecorder(out, n_atoms=n_atoms, dt_ps=dt_ps, prefix=label)

    try:
        samples = fesmod.run_umbrella(engine, cvset, string, k=wf, fes_kw=cfg["fes"],
                                      init_states=init_states, recorder=recorder, logger=logger)
    finally:
        rec_summary = recorder.close() if recorder else None  # close even if sampling raises

    return finalize_fes(cfg, out, cvset, string, samples, rec_summary, logger=logger,
                        label=label, segment_bounds=segment_bounds, result=result)


def finalize_fes(cfg: dict, out, cvset, string, samples, rec_summary, logger=print,
                 label: str = "production", segment_bounds: Optional[List[int]] = None,
                 result: Optional[dict] = None) -> dict:
    """MBAR PMF -> forward barrier -> TS extraction -> plots, from already-collected window samples.

    Shared by the serial in-process path (run_production_fes) and the per-window parallel path, which
    concatenates its subprocess recordings into the same rec_summary shape first."""
    from fescape import fes as fesmod, analysis
    from .tsextract import extract_ts

    out = Path(out)
    _clear_published_fes(out)
    result = result if result is not None else {"fes": None, "recording": None, "ts": [], "barrier_kcal": None}
    result["recording"] = rec_summary
    wf = cfg["fes"]["window_force"]

    estimator = str(cfg["fes"].get("estimator", "mbar")).lower()
    if estimator != "mbar":
        # Only MBAR is wired into production. `meanforce` exists (fes.fes_meanforce) but is not called here
        # and has a known sign/torsion-derivative issue; fail loudly rather than silently running MBAR.
        raise NotImplementedError(
            f"fes.estimator={estimator!r} is not implemented in production; only 'mbar' is. "
            "Remove the override (or set estimator: mbar).")
    fes_result = fesmod.fes_mbar(samples, string.images, wf, cvset, fes_kw=cfg["fes"])
    # MBAR failure guards (do NOT save results/the stage sentinel, else the failure is logged as a
    # bogus barrier and the next run skips the stage as "complete"). NaN in EDGE bins is normal (empty
    # histogram bins), so only an all-NaN PMF or any infinite value counts as failure.
    Fs = np.asarray(fes_result["F_s"], float)
    if np.any(np.isinf(Fs)):
        raise RuntimeError(f"[{label}] MBAR PMF contains infinite values (MBAR did not converge); "
                           "not saving results. Improve window overlap / sampling.")
    if not np.any(np.isfinite(Fs)):
        raise RuntimeError(
            f"[{label}] MBAR PMF is entirely non-finite (window overlap/sampling insufficient); "
            "not saving results. Increase window overlap, window_steps, or the number of windows.")
    _validate_fes_acceptance(
        fes_result, string, cvset, cfg["fes"], segment_bounds=segment_bounds, label=label)
    fes_result.update(fesmod.analyze_fes_blocks(
        samples, string.images, wf, cvset, fes_kw=cfg["fes"], lam=fes_result.get("lambda"),
        segment_bounds=segment_bounds))
    result["fes"] = fes_result
    # Forward activation barrier = global maximum minus the REACTANT-SIDE basin (lowest point up to the
    # peak), not the full PMF range — the latter over-counts when the product basin is lower than the
    # reactant. The same helper supplies the PMF figure title.
    barrier = analysis.forward_barrier(Fs)
    result["barrier_kcal"] = barrier
    logger(f"[{label}] PMF barrier = {barrier:.2f} kcal/mol")

    if rec_summary and rec_summary.get("nc"):
        result["ts"] = extract_ts(rec_summary, fes_result, string, cvset, cfg["topology"], out,
                                  segment_bounds=segment_bounds, logger=logger)
    else:
        logger(f"[{label}] record_stride=0 -> no TS structure extracted (set record_stride>0 for `ts`)")

    analysis.save_results(out, string.images, fes_result)
    _write_sampling_report(out, fes_result, barrier)
    try:
        analysis.plot_pmf(fes_result, out / "pmf.png")
        if "F_z" in fes_result:
            analysis.plot_fes_2d(fes_result, out / "fes_2d.png")
    except Exception as exc:  # plots are best-effort
        logger(f"[{label}] skipped plots: {exc}")
    return result


def _clear_published_fes(out: Path) -> None:
    """Invalidate prior result/TS artifacts before a new estimator attempt can fail."""
    from .tsextract import _clear_old_ts

    out = Path(out)
    for name in ("fes.npz", "string_final.npy", "pmf.png", "fes_2d.png", "sampling.md"):
        (out / name).unlink(missing_ok=True)
    _clear_old_ts(out)


def _write_sampling_report(out, result, barrier):
    from .render import atomic_write_text
    lines = ["# Free-energy sampling", "",
             f"PMF barrier along the configured first-to-last path: **{barrier:.3f} kcal/mol**.", "",
             "Check that the path runs from the intended reactant to product. A PMF maximum is a "
             "candidate transition region. Sample support and window overlap passed the configured "
             "checks; this does not establish time convergence or a dynamical transition state. "
             "The shaded PMF band is ±1 pointwise MBAR standard error, not a 95% interval.", "",
             "## Window support", "", "| Window | Retained CV samples | Timeseries effective count |",
             "|---:|---:|---:|"]
    for i, (count, effective) in enumerate(zip(result.get("n_samples_uncorrelated", []),
                                               result.get("timeseries_neff", []))):
        lines.append(f"| {i} | {count} | {effective:.1f} |")
    if "block_valid" in result:
        lines += ["", "## Chronological blocks", "",
                  "Each row uses the corresponding time block from every window. "
                  "Compare supported block estimates for drift. These blocks are not independent "
                  "replicas and do not by themselves define a confidence interval or convergence.", "",
                  "| Block | Barrier (kcal/mol) | Sampling support |", "|---:|---:|---|"]
        for i, (valid, value, message) in enumerate(zip(result["block_valid"], result["block_barriers"],
                                                        result["block_failure_messages"])):
            number = f"{value:.3f}" if valid and np.isfinite(value) else "unresolved"
            reason = "passed configured checks" if valid else str(message).replace("|", "/").replace("\n", " ")
            lines.append(f"| {i + 1} | {number} | {reason} |")
    lines += ["", "Use `fescape ts --dry-run` to inspect the available starting ensemble and "
              "shooting budget. Extend the relevant windows if coverage or slow-coordinate "
              "equilibration is insufficient.", ""]
    atomic_write_text(Path(out) / "sampling.md", "\n".join(lines))


def _validate_fes_acceptance(fes_result, string, cvset, fes_cfg, segment_bounds=None,
                             label: str = "production") -> None:
    """Reject an MBAR result that lacks correlated-sample support, window overlap, or a sampled TS."""
    failures = []
    n_windows = int(len(string.images))
    min_eff = int(fes_cfg.get("min_effective_samples", 50))
    n_eff = np.asarray(fes_result.get("n_samples_uncorrelated", []), int)
    if n_eff.shape != (n_windows,):
        failures.append(
            f"effective-sample diagnostics have shape {n_eff.shape}, expected {(n_windows,)}")
    elif np.any(n_eff < min_eff):
        bad = np.flatnonzero(n_eff < min_eff)
        failures.append(
            f"effective samples below {min_eff} in windows "
            f"{[(int(i), int(n_eff[i])) for i in bad[:12]]}")

    min_overlap = float(fes_cfg.get("min_neighbor_overlap", 0.03))
    adjacent = np.asarray(fes_result.get("adjacent_overlap", []), float)
    n_edges = max(n_windows - 1, 0)
    if adjacent.shape != (n_edges,):
        failures.append(
            f"neighbor-overlap diagnostics have shape {adjacent.shape}, expected {(n_edges,)}")
    elif np.any(~np.isfinite(adjacent) | (adjacent < min_overlap)):
        bad = np.flatnonzero(~np.isfinite(adjacent) | (adjacent < min_overlap))
        failures.append(
            f"neighbor overlap below {min_overlap:.3f} at edges "
            f"{[(int(i), int(i + 1), float(adjacent[i])) for i in bad[:12]]}")

    F = np.asarray(fes_result["F_s"], float)
    s = np.asarray(fes_result["s"], float)
    finite = np.isfinite(F)
    idx = np.flatnonzero(finite)
    if idx.size and np.any(~finite[idx[0]:idx[-1] + 1]):
        gaps = np.flatnonzero(~finite[idx[0]:idx[-1] + 1]) + idx[0]
        failures.append(f"unsampled internal PMF bins {gaps[:12].tolist()}")

    if bool(fes_cfg.get("require_internal_maximum", True)):
        from .fes import arc_labels
        labels = arc_labels(np.asarray(string.images, float), cvset)
        bounds = list(segment_bounds) if segment_bounds is not None else [len(labels)]
        starts = [0] + [b - 1 for b in bounds[:-1]]
        for seg, (i0, i1) in enumerate(zip(starts, bounds), start=1):
            lo, hi = float(labels[i0]), float(labels[i1 - 1])
            region = np.flatnonzero(finite & (s >= lo - 1e-9) & (s <= hi + 1e-9))
            if len(region) < 3:
                failures.append(
                    f"segment {seg} has only {len(region)} finite PMF bins")
                continue
            fmax = float(np.max(F[region]))
            at_start = bool(np.isclose(F[region[0]], fmax, rtol=1e-8, atol=1e-8))
            at_end = bool(np.isclose(F[region[-1]], fmax, rtol=1e-8, atol=1e-8))
            if at_start or at_end:
                side = "both boundaries" if at_start and at_end else ("start" if at_start else "end")
                boundary = int(region[0] if at_start else region[-1])
                failures.append(
                    f"segment {seg} PMF maximum reaches its sampled {side} (s={s[boundary]:.3f}); "
                    "the barrier has not turned over inside the declared path")

    if failures:
        raise RuntimeError(
            f"[{label}] MBAR acceptance failed; not saving FES/TS artifacts: " + "; ".join(failures))
