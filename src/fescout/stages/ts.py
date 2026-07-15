"""Stage — `fescout ts`: committor (pB) validation of the TS from a prior string/umbrella run.

Finds the TS structure(s) written by `string`/`umbrella` (``ts.rst7`` for a concerted reaction, or
``ts_1.rst7``, ``ts_2.rst7`` … for multi-step), shoots unbiased trajectories from each, and reports pB.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np

from ..committor import shoot_committor, committor_distribution
from ..tsextract import select_shooting_points, load_ts_meta
from ..render import atomic_write_text


def _json_safe(obj):
    """Replace non-finite floats (pB can be NaN when nothing commits) with None so the committor JSON is
    standard (strict parsers reject bare ``NaN``)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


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
            "no TS structure found; run `fescout string` or `fescout umbrella` first "
            "(with record_stride > 0 so a TS structure is extracted)")
    com = cfg["committor"]
    if com.get("basin_R") is None or com.get("basin_P") is None:
        raise ValueError("committor needs basin_R and basin_P in the config")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    out = Path(workdir) / "d_committor"
    out.mkdir(parents=True, exist_ok=True)

    n_points = int(com.get("n_shot_points", 1) or 1)
    n_shots, max_steps, check_every = int(com["n_shots"]), int(com["max_steps"]), int(com["check_every"])
    results = []
    for ts_path in ts_files:
        method_dir = ts_path.parent
        pos = read_positions_ang(str(ts_path), cfg["topology"])
        engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=str(ts_path),
                              engine_kw=cfg["engine"])
        engine.build(positions_ang=pos)

        points = []
        if n_points > 1:
            prefix = "umbrella" if method_dir.name == "d_umbrella" else "string"
            # shoot THIS TS's barrier, not the global PMF maximum (a multi-step run has several)
            barrier_s = load_ts_meta(method_dir, logger=logger).get(ts_path.name, {}).get("barrier_s")
            points = select_shooting_points(method_dir, prefix, cvset, n_points, barrier_s=barrier_s)
        if points:
            logger(f"[ts] committor distribution from {len(points)} near-barrier frames ({ts_path.name})")
            res = committor_distribution(engine, cvset, points, com["basin_R"], com["basin_P"],
                                         n_shots, max_steps, check_every, logger=logger)
        else:
            logger(f"[ts] committor shooting from {ts_path.name}")
            res = shoot_committor(engine, cvset, pos, com["basin_R"], com["basin_P"],
                                  n_shots, max_steps, check_every, logger=logger)
            # name by method + TS so d_umbrella/ts.rst7 and d_swarm/ts.rst7 don't collide
            np.save(out / f"outcomes_{method_dir.name}_{ts_path.stem}.npy", np.array(res.pop("outcomes")))
        res["ts"] = str(ts_path)
        results.append(res)

    atomic_write_text(out / "committor.json", json.dumps({"committor": _json_safe(results)}, indent=2))
    logger(f"[ts] committor -> {committor_output(workdir)}")
    return committor_output(workdir)
