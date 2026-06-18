"""Committor (pB) analysis for `fesflow ts`.

From a transition-state structure, shoot many short UNBIASED trajectories with fresh random
Maxwell-Boltzmann velocities and classify each as reaching the reactant (R) or product (P) basin.
pB = n_P / (n_P + n_R). A genuine TS has pB ~ 0.5; a shooting-point *ensemble* near the barrier gives the
committor distribution (peaked at 0.5 for a good reaction coordinate).

Basins are CV-space predicates from the config, e.g.::

    committor:
      basin_R: {cv: phi, op: '<', val: -1.0}     # single condition, or
      basin_P: [{cv: phi, op: '>', val: 0.5}, {cv: psi, op: '<', val: 0.0}]   # AND of conditions
"""
from __future__ import annotations

from typing import List

import numpy as np

_OPS = {"<": lambda a, b: a < b, "lt": lambda a, b: a < b,
        ">": lambda a, b: a > b, "gt": lambda a, b: a > b}


def in_basin(cv_vec: np.ndarray, basin, cv_names: List[str]) -> bool:
    """True if the CV vector satisfies every condition of ``basin`` (a dict or list of dicts)."""
    conds = basin if isinstance(basin, (list, tuple)) else [basin]
    for c in conds:
        ref = c["cv"]
        idx = int(ref) if isinstance(ref, int) else cv_names.index(ref)
        op = _OPS.get(str(c["op"]))
        if op is None:
            raise ValueError(f"committor basin op {c['op']!r} not one of {sorted(_OPS)}")
        if not op(float(cv_vec[idx]), float(c["val"])):
            return False
    return True


def shoot_committor(engine, cvset, positions_ang, basin_R, basin_P, n_shots: int, max_steps: int,
                    check_every: int, base_seed: int = 90001, logger=print) -> dict:
    """Shoot ``n_shots`` unbiased trajectories from ``positions_ang`` and return the committor result."""
    cv_names = cvset.names
    engine.clear_restraints()
    n_R = n_P = n_U = 0
    outcomes: List[str] = []
    for shot in range(n_shots):
        engine.set_positions(positions_ang)
        engine.thermalize(base_seed + 7919 * shot)   # fresh random velocities each shot
        outcome = "U"
        steps = 0
        while steps < max_steps:
            engine.run(check_every)
            steps += check_every
            z = engine.cv()
            if in_basin(z, basin_P, cv_names):
                outcome = "P"; break
            if in_basin(z, basin_R, cv_names):
                outcome = "R"; break
        outcomes.append(outcome)
        n_P += outcome == "P"; n_R += outcome == "R"; n_U += outcome == "U"
    committed = n_R + n_P
    pB = n_P / committed if committed else float("nan")
    logger(f"[committor] pB={pB:.3f}  (P={n_P}, R={n_R}, uncommitted={n_U}/{n_shots})")
    return {"pB": pB, "n_P": n_P, "n_R": n_R, "n_uncommitted": n_U, "n_shots": n_shots,
            "outcomes": outcomes}
