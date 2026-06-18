"""Stage 4 — ML/MM swarm-string FES via the swarmfes library, seeded from the released endpoints."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .release import release_output


def swarm_output(workdir: Path) -> Path:
    return Path(workdir) / "d_swarm" / "string_final.npy"


def run_swarm(cfg: dict, workdir: Path, do_fes: bool = True, logger=print) -> Path:
    from swarmfes.config import build_cvset, read_positions_ang
    from swarmfes.string import String
    from swarmfes.smwst import SMwSTRunner
    from swarmfes.engines.openmm_nnpmm import OpenMMEngine
    from swarmfes import fes as fesmod, analysis

    rel_r = str(release_output(workdir, "R"))
    rel_p = str(release_output(workdir, "P"))
    for p in (rel_r, rel_p):
        if not Path(p).exists():
            raise FileNotFoundError(f"release output missing: {p}")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    k = float(cfg.get("restraint_force_k", 60.0))
    react = read_positions_ang(rel_r, cfg["topology"])
    prod = read_positions_ang(rel_p, cfg["topology"])
    z0, z1 = cvset.value(react), cvset.value(prod)
    logger(f"[swarm] {len(cvset)} CVs, ML region {len(ml_atoms)} atoms; "
           f"endpoint CVs R={np.round(z0,3)} P={np.round(z1,3)}")

    string = String.linear(z0, z1, cfg["smwst"]["n_images"], periods=cvset.periods)
    engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=rel_r, engine_kw=cfg["engine"])
    engine.build(positions_ang=react)
    out = Path(workdir) / "d_swarm"
    out.mkdir(parents=True, exist_ok=True)

    runner = SMwSTRunner(engine, cvset, string, k=k, swarm_kw=cfg["swarm"],
                         smwst_kw=cfg["smwst"], outdir=out / "smwst", logger=logger)
    res = runner.run(init_positions=react)

    fes_result = None
    if do_fes:
        wf = float(cfg["fes"]["window_force"])
        samples = fesmod.run_umbrella(engine, cvset, res.string, k=wf, fes_kw=cfg["fes"],
                                      init_states=runner.image_states, logger=logger)
        fes_result = fesmod.fes_mbar(samples, res.string.images, wf, cvset, fes_kw=cfg["fes"])
        barrier = float(np.nanmax(fes_result["F_s"]) - np.nanmin(fes_result["F_s"]))
        logger(f"[swarm] PMF barrier = {barrier:.2f} kcal/mol")

    analysis.save_results(out, res.string.images, fes_result)
    try:
        analysis.plot_convergence(res.history, out / "convergence.png")
        if fes_result is not None:
            analysis.plot_pmf(fes_result, out / "pmf.png")
            analysis.plot_fes_2d(fes_result, out / "fes_2d.png")
    except Exception as exc:  # plots are a best-effort extra (missing matplotlib, headless backend, …)
        logger(f"[swarm] skipped plots: {exc}")
    logger(f"[swarm] done (converged={res.converged}, {res.n_iterations} iters) -> {out}")
    return swarm_output(workdir)
