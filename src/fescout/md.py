"""Unbiased dynamics with the same Hamiltonian used by FES sampling."""
from pathlib import Path
import json


def run_md(cfg, workdir, *, steps, record_stride=100, seed=20260915, minimize=False, logger=print):
    from .cvsetup import build_cvset
    from .engines.openmm_nnpmm import OpenMMEngine
    from .recorder import TrajectoryRecorder
    from .stages.prepared import write_restart
    if steps < 1 or record_stride < 1 or seed < 1:
        raise ValueError("steps, record_stride and seed must be positive integers")
    out = Path(workdir)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("md.json", "trajectory.nc", "final.rst7")):
        raise FileExistsError(f"MD output already exists in {out}; choose a new workdir")
    engine = OpenMMEngine(build_cvset(cfg["cvs"], allow_empty=True), cfg["topology"], cfg["ml_region"],
                          coords=cfg["reactant"], engine_kw=cfg["engine"])
    engine.set_integrator_seed(seed)
    recorder = None
    try:
        engine.build()
        engine.clear_restraints()
        if minimize:
            engine.minimize()
        engine.thermalize(seed)
        recorder = TrajectoryRecorder(out, n_atoms=len(engine.get_positions()),
                                      dt_ps=engine.cfg["timestep_fs"] / 1000, prefix="trajectory")
        recorder.record(engine, step=0)
        done = 0
        while done < steps:
            take = min(record_stride, steps - done)
            engine.run(take)
            done += take
            recorder.record(engine, step=done)
        write_restart(out / "final.rst7", engine.get_positions(), engine.get_box())
        metadata = engine.provenance()
        metadata.update(steps=steps, seed=seed, record_stride=record_stride,
                        minimized=bool(minimize), bias="none")
        (out / "md.json").write_text(json.dumps(metadata, indent=2) + "\n")
        logger(f"[md] {engine.mode} {engine.cfg['ensemble']}, {steps} steps -> {out}")
    finally:
        if recorder is not None:
            recorder.close()
        engine.close()
    return out / "final.rst7"
