"""Stage — `fescout string`: ML/MM swarm-string (SMwST) FES, seeded from the released endpoints.

SMwST optimizes the window path; the shared free-energy back end then records frames, runs MBAR, and
extracts the TS structure(s). (Kept as ``run_swarm`` / ``swarm_output`` for the pipeline registry.)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .release import release_output
from .umbrella import _run_or_fan_out


def swarm_output(workdir: Path) -> Path:
    # the FES artifact (written only when do_fes) is the completion sentinel — NOT string_final.npy,
    # which `--no-fes` also writes, so `--no-fes` must not count the stage as FES-complete.
    return Path(workdir) / "d_swarm" / "fes.npz"


def run_swarm(cfg: dict, workdir: Path, do_fes: bool = True, logger=print) -> Path:
    from fescout.cvsetup import build_cvset, read_positions_ang
    from fescout.string import String
    from fescout.smwst import SMwSTRunner
    from fescout.engines.openmm_nnpmm import OpenMMEngine
    from fescout import analysis

    rel_r = str(release_output(workdir, "R"))
    rel_p = str(release_output(workdir, "P"))
    for p in (rel_r, rel_p):
        if not Path(p).exists():
            raise FileNotFoundError(f"release output missing: {p}")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    k = float(cfg["restraint_force_k"])
    react = read_positions_ang(rel_r, cfg["topology"])
    prod = read_positions_ang(rel_p, cfg["topology"])
    z0, z1 = cvset.value(react), cvset.value(prod)
    logger(f"[string] {len(cvset)} CVs, ML region {len(ml_atoms)} atoms; "
           f"endpoint CVs R={np.round(z0,3)} P={np.round(z1,3)}")

    n_images = cfg["smwst"]["n_images"]
    intermediates = cfg.get("intermediates")
    if intermediates:
        # initial path through R -> intermediates -> P (better SMwST start for multi-step reactions)
        from ..rxnpath import initial_string_from_structures
        struct_paths = [rel_r] + [str(p) for p in intermediates] + [rel_p]
        string = initial_string_from_structures(struct_paths, cvset, cfg["topology"], n_images)
        logger(f"[string] initial path through {len(struct_paths)} structures "
               f"({len(intermediates)} intermediate(s))")
    else:
        string = String.linear(z0, z1, n_images, periods=cvset.periods)
    engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=rel_r, engine_kw=cfg["engine"])
    engine.build(positions_ang=react)
    out = Path(workdir) / "d_swarm"
    out.mkdir(parents=True, exist_ok=True)

    runner = SMwSTRunner(engine, cvset, string, k=k, swarm_kw=cfg["swarm"],
                         smwst_kw=cfg["smwst"], outdir=out / "smwst", logger=logger)
    res = runner.run(init_positions=react)

    _run_or_fan_out(cfg, out, cvset, res.string, engine, runner.image_states, do_fes, logger,
                    label="string", segment_bounds=None, config_path=cfg.get("_config_path"))
    try:
        analysis.plot_convergence(res.history, out / "convergence.png")
    except Exception as exc:  # convergence plot is a best-effort extra
        logger(f"[string] skipped convergence plot: {exc}")
    logger(f"[string] done (converged={res.converged}, {res.n_iterations} iters) -> {out}")
    return swarm_output(workdir)
