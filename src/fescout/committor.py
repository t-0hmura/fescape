"""Committor (pB) analysis for `fescout ts`.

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
    if check_every < 1:
        raise ValueError(f"committor check_every must be >= 1 (got {check_every})")
    cv_names = cvset.names
    engine.clear_restraints()
    n_R = n_P = n_U = 0
    n_start_in_basin = 0
    outcomes: List[str] = []
    for shot in range(n_shots):
        engine.set_positions(positions_ang)
        engine.thermalize(base_seed + 7919 * shot)   # fresh random velocities each shot
        # Classify at t=0. A shooting point already sitting in a basin has committor 0 or 1 by definition
        # (first-hitting time zero); propagating it and recording where it ENDS up would mis-score it (a
        # start-in-P shot that later wanders into R would be counted R). Assign its basin immediately and
        # do not propagate.
        z0 = engine.cv()
        p0, r0 = in_basin(z0, basin_P, cv_names), in_basin(z0, basin_R, cv_names)
        if p0 and r0:
            raise ValueError(f"committor basin_R and basin_P both match the shooting point at CV "
                             f"{np.asarray(z0)}; the basins overlap — make them disjoint.")
        if p0 or r0:
            n_start_in_basin += 1
            outcome = "P" if p0 else "R"
            outcomes.append(outcome)
            n_P += p0; n_R += r0
            continue
        outcome = "U"
        steps = 0
        while steps < max_steps:
            chunk = min(check_every, max_steps - steps)   # clamp the last chunk so total <= max_steps
            engine.run(chunk)
            steps += chunk
            z = engine.cv()
            in_P, in_R = in_basin(z, basin_P, cv_names), in_basin(z, basin_R, cv_names)
            if in_P and in_R:  # ambiguous: overlapping basin definitions would silently bias pB
                raise ValueError(f"committor basin_R and basin_P both match at CV {np.asarray(z)}; "
                                 "the basins overlap — make basin_R and basin_P disjoint.")
            if in_P:
                outcome = "P"; break
            if in_R:
                outcome = "R"; break
        outcomes.append(outcome)
        n_P += outcome == "P"; n_R += outcome == "R"; n_U += outcome == "U"
    committed = n_R + n_P
    pB = n_P / committed if committed else float("nan")
    # pB is conditional on committing within max_steps. With few committed shots it can read 0.000 or
    # 1.000 — or a perfect 0.500 — on almost no evidence, so the committed fraction and a binomial
    # standard error travel WITH the number and the caller can gate on them.
    frac = committed / n_shots if n_shots else 0.0
    se = float(np.sqrt(pB * (1.0 - pB) / committed)) if committed else float("nan")
    # Wilson 95% interval, not the Wald sqrt(p(1-p)/n): the Wald half-width is 0 at pB=0 or 1 (e.g. 40/40
    # to P would report +-0.000), which reads as false certainty. Wilson stays finite at the boundaries.
    ci_lo = ci_hi = float("nan")
    if committed:
        z = 1.959963985
        d = 1.0 + z * z / committed
        c = pB + z * z / (2 * committed)
        h = z * np.sqrt(pB * (1 - pB) / committed + z * z / (4 * committed * committed))
        ci_lo, ci_hi = float((c - h) / d), float((c + h) / d)
    logger(f"[committor] pB={pB:.3f} (Wilson95 {ci_lo:.3f}-{ci_hi:.3f}; Wald +-{se:.3f}) "
           f"(P={n_P}, R={n_R}, uncommitted={n_U}/{n_shots}, committed {100 * frac:.0f}%)")
    if committed < max(5, n_shots // 4):
        logger(f"[committor] WARNING: only {committed}/{n_shots} shots committed within max_steps "
               f"({max_steps}); pB is a finite-time conditional probability, not the committor. "
               "Raise committor.max_steps or widen the basins.")
    if n_start_in_basin:
        logger(f"[committor] WARNING: {n_start_in_basin}/{n_shots} shooting points were ALREADY inside a "
               "basin at t=0 — the extracted structure is not on the barrier.")
    return {"pB": pB, "pB_stderr": se, "pB_ci95": [ci_lo, ci_hi], "n_P": n_P, "n_R": n_R,
            "n_uncommitted": n_U, "n_shots": n_shots, "committed_fraction": frac,
            "n_start_in_basin": n_start_in_basin, "outcomes": outcomes}


def committor_distribution(engine, cvset, points, basin_R, basin_P, n_shots: int, max_steps: int,
                           check_every: int, logger=print) -> dict:
    """Committor distribution over a shooting-point ensemble near the barrier.

    Shoots ``n_shots`` trajectories from each point; the spread of per-point pB tests the reaction
    coordinate (a good TS ensemble peaks at pB ~ 0.5)."""
    per_point = []
    for pi, pos in enumerate(points):
        res = shoot_committor(engine, cvset, pos, basin_R, basin_P, n_shots, max_steps, check_every,
                              base_seed=90001 + 1009 * pi, logger=lambda *_: None)
        logger(f"[committor] point {pi:2d}: pB={res['pB']:.3f} "
               f"(P={res['n_P']}, R={res['n_R']}, U={res['n_uncommitted']})")
        per_point.append({k: v for k, v in res.items() if k != "outcomes"})
    pBs = np.array([p["pB"] for p in per_point if np.isfinite(p["pB"])])
    mean = float(np.mean(pBs)) if pBs.size else float("nan")
    logger(f"[committor] distribution over {len(points)} points: <pB>={mean:.3f} "
           f"(std {float(np.std(pBs)) if pBs.size else float('nan'):.3f})")
    return {"pB_mean": mean, "n_points": len(points),
            "pB_distribution": [p["pB"] for p in per_point], "per_point": per_point}
