"""Shared free-energy back end for the `string` and `umbrella` methods.

Both methods end the same way: umbrella-sample a set of windows (recording energy + structure every
``record_stride`` steps), build the PMF with MBAR, and extract the TS structure(s) at the barrier(s).
``string`` optimizes the window path first (SMwST); ``umbrella`` takes a fixed user-defined path. This
module owns the common tail so the two stages differ only in how they produce the window string.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


def run_production_fes(cfg: dict, outdir, cvset, string, engine, init_states,
                       do_fes: bool, logger=print, label: str = "production",
                       segment_bounds: Optional[List[int]] = None) -> dict:
    """Umbrella-sample `string` (recording), build the MBAR PMF, extract TS structure(s), save artifacts.

    Returns {fes, recording, ts, barrier_kcal}."""
    from fescout import fes as fesmod, analysis
    from fescout.recorder import TrajectoryRecorder

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    result = {"fes": None, "recording": None, "ts": [], "barrier_kcal": None}

    if not do_fes:
        analysis.save_results(out, string.images, None)
        return result

    wf = float(cfg["fes"]["window_force"])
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
    from fescout import fes as fesmod, analysis
    from .tsextract import extract_ts

    out = Path(out)
    result = result if result is not None else {"fes": None, "recording": None, "ts": [], "barrier_kcal": None}
    result["recording"] = rec_summary
    wf = float(cfg["fes"]["window_force"])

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
    result["fes"] = fes_result
    # Forward activation barrier = global maximum minus the REACTANT-SIDE basin (lowest point up to the
    # peak), not the full PMF range — the latter over-counts when the product basin is lower than the
    # reactant. (Per-step barriers are computed the same way in tsextract.)
    i_peak = int(np.nanargmax(Fs))
    reactant_basin = float(np.nanmin(Fs[:i_peak + 1])) if i_peak > 0 else float(Fs[i_peak])
    barrier = float(Fs[i_peak] - reactant_basin)
    result["barrier_kcal"] = barrier
    logger(f"[{label}] PMF barrier = {barrier:.2f} kcal/mol")

    if rec_summary and rec_summary.get("nc"):
        result["ts"] = extract_ts(rec_summary, fes_result, string, cvset, cfg["topology"], out,
                                  segment_bounds=segment_bounds, logger=logger)
    else:
        logger(f"[{label}] record_stride=0 -> no TS structure extracted (set record_stride>0 for `ts`)")

    analysis.save_results(out, string.images, fes_result)
    try:
        analysis.plot_pmf(fes_result, out / "pmf.png")
        if "F_z" in fes_result:
            analysis.plot_fes_2d(fes_result, out / "fes_2d.png")
    except Exception as exc:  # plots are best-effort
        logger(f"[{label}] skipped plots: {exc}")
    return result
