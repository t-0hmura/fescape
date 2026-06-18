"""Stage — `fesflow ts`: committor (pB) validation of the TS from a prior string/umbrella run.

Finds the TS structure(s) written by `string`/`umbrella` (``ts.rst7`` for a concerted reaction, or
``ts_1.rst7``, ``ts_2.rst7`` … for multi-step), shoots unbiased trajectories from each, and reports pB.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np

from ..committor import shoot_committor


def committor_output(workdir: Path) -> Path:
    return Path(workdir) / "d_committor" / "committor.json"


def _locate_ts(workdir: Path, cfg: dict) -> List[Path]:
    com = cfg.get("committor") or {}
    if com.get("ts"):
        p = Path(com["ts"])
        if not p.is_absolute():
            p = Path(cfg.get("_root", workdir)) / com["ts"]
        return [p]
    found: List[Path] = []
    for d in ("d_umbrella", "d_swarm"):
        base = Path(workdir) / d
        if (base / "ts.rst7").exists():
            found.append(base / "ts.rst7")
        else:
            found.extend(sorted(base.glob("ts_*.rst7")))
    return found


def run_committor_stage(cfg: dict, workdir: Path, logger=print) -> Path:
    from swarmfes.config import build_cvset, read_positions_ang
    from swarmfes.engines.openmm_nnpmm import OpenMMEngine

    ts_files = _locate_ts(Path(workdir), cfg)
    if not ts_files:
        raise FileNotFoundError(
            "no TS structure found; run `fesflow string` or `fesflow umbrella` first "
            "(with record_stride > 0 so a TS structure is extracted)")
    com = cfg["committor"]
    if com.get("basin_R") is None or com.get("basin_P") is None:
        raise ValueError("committor needs basin_R and basin_P in the config")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    out = Path(workdir) / "d_committor"
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for ts_path in ts_files:
        pos = read_positions_ang(str(ts_path), cfg["topology"])
        engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=str(ts_path),
                              engine_kw=cfg["engine"])
        engine.build(positions_ang=pos)
        logger(f"[ts] committor shooting from {ts_path.name}")
        res = shoot_committor(engine, cvset, pos, com["basin_R"], com["basin_P"],
                              n_shots=int(com["n_shots"]), max_steps=int(com["max_steps"]),
                              check_every=int(com["check_every"]), logger=logger)
        res["ts"] = str(ts_path)
        np.save(out / f"outcomes_{ts_path.stem}.npy", np.array(res["outcomes"]))
        results.append({k: v for k, v in res.items() if k != "outcomes"})

    with open(out / "committor.json", "w") as fh:
        json.dump({"committor": results}, fh, indent=2)
    logger(f"[ts] committor -> {committor_output(workdir)}")
    return committor_output(workdir)
