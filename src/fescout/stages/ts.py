"""Stage — `fescout ts`: committor assessment of candidates from a prior string/umbrella run.

Finds the TS structure(s) written by `string`/`umbrella` (``ts.rst7`` for a concerted reaction, or
``ts_1.rst7``, ``ts_2.rst7`` … for multi-step), shoots unbiased trajectories, and reports per-point pB,
uncertainty and censoring. Running the stage does not itself certify a dynamical TS ensemble.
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
            # numeric suffix order, NOT lexicographic: sorted() would place ts_10 before ts_2 and misalign
            # the positional per-TS `committor.basins`.
            found.extend(sorted(base.glob("ts_*.rst7"),
                                key=lambda p: int(p.stem.split("_")[1])))
    return found


def run_committor_stage(cfg: dict, workdir: Path, logger=print) -> Path:
    from fescout.cvsetup import build_cvset, read_positions_ang
    from fescout.engines.openmm_nnpmm import OpenMMEngine

    ts_files = _locate_ts(Path(workdir), cfg)
    if not ts_files:
        raise FileNotFoundError(
            "no TS candidate found; run `fescout string` or `fescout umbrella` first "
            "(with record_stride > 0 so a candidate structure is extracted)")
    com = cfg["committor"]
    # Accept EITHER a global basin_R/basin_P pair OR a per-TS `basins` list (for a multi-step reaction,
    # TS1 commits to R<->I, TS2 to I<->P). Requiring the global pair even when `basins` is supplied made
    # the advertised multi-step form unusable on its own.
    _has_global = com.get("basin_R") is not None and com.get("basin_P") is not None
    if not _has_global and not com.get("basins"):
        raise ValueError("committor needs either global basin_R + basin_P, or a per-TS `basins` list")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    out = Path(workdir) / "d_committor"
    out.mkdir(parents=True, exist_ok=True)

    n_points = int(com.get("n_shot_points", 1) or 1)
    n_shots, max_steps, check_every = int(com["n_shots"]), int(com["max_steps"]), int(com["check_every"])
    # A multi-step reaction needs ADJACENT basins per TS: TS1 commits to R or the intermediate, TS2 to the
    # intermediate or P. Applying one global R/P pair to every TS asks TS1 to reach a product it cannot
    # reach in one step, which reads as "uncommitted" or, worse, as a confident pB from the few shots that
    # ran the whole way. `committor.basins: [{basin_R:.., basin_P:..}, ...]` supplies them in TS order.
    basins = com.get("basins")
    if basins is not None:
        if len(basins) != len(ts_files):
            raise ValueError(
                f"committor.basins has {len(basins)} entry/entries but {len(ts_files)} transition state(s) "
                f"were extracted ({[p.name for p in ts_files]}). Give one {{basin_R, basin_P}} per TS, in "
                "order, or drop the key to use the single global basin_R/basin_P for all of them.")
        for j, b in enumerate(basins):
            if not (isinstance(b, dict) and "basin_R" in b and "basin_P" in b):
                raise ValueError(f"committor.basins[{j}] must be a mapping with basin_R and basin_P")

    def basins_for(j):
        return (basins[j]["basin_R"], basins[j]["basin_P"]) if basins else (com["basin_R"], com["basin_P"])

    results = []
    for j, ts_path in enumerate(ts_files):
        b_R, b_P = basins_for(j)
        method_dir = ts_path.parent
        candidate = load_ts_meta(method_dir, logger=logger).get(ts_path.name, {})
        pos = read_positions_ang(str(ts_path), cfg["topology"])
        engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=str(ts_path),
                              engine_kw=cfg["engine"])
        try:
            engine.build(positions_ang=pos)

            points = []
            if n_points > 1:
                prefix = "umbrella" if method_dir.name == "d_umbrella" else "string"
                # shoot THIS TS's barrier, not the global PMF maximum (a multi-step run has several)
                barrier_s = candidate.get("barrier_s")
                points = select_shooting_points(method_dir, prefix, cvset, n_points, barrier_s=barrier_s)
            if points:
                logger(f"[ts] committor distribution from {len(points)} near-barrier frames ({ts_path.name})")
                res = committor_distribution(engine, cvset, points, b_R, b_P,
                                             n_shots, max_steps, check_every, logger=logger)
            else:
                logger(f"[ts] committor shooting from candidate {ts_path.name}")
                res = shoot_committor(engine, cvset, pos, b_R, b_P,
                                      n_shots, max_steps, check_every, logger=logger)
                # name by method + TS so d_umbrella/ts.rst7 and d_swarm/ts.rst7 don't collide
                np.save(out / f"outcomes_{method_dir.name}_{ts_path.stem}.npy", np.array(res["outcomes"]))
            res["ts"] = str(ts_path)
            res["candidate"] = candidate or {"candidate_kind": "unspecified_structure",
                                             "scientific_status": "candidate"}
            res["n_shot_points_requested"] = n_points
            res["n_shot_points_used"] = len(points) if points else 1
            res["basin_R"], res["basin_P"] = b_R, b_P
            logger(f"[ts] {ts_path.name}: {res['assessment']['status']}; "
                   "inspect pointwise uncertainty and censoring; TSE validation remains unassigned")
            results.append(res)

        finally:
            engine.close()

    atomic_write_text(out / "committor.json", json.dumps({"committor": _json_safe(results)},
                                                        indent=2, allow_nan=False))
    logger(f"[ts] committor -> {committor_output(workdir)}")
    return committor_output(workdir)
