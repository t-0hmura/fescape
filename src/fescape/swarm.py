"""Swarm of trajectories at one image: restrained equilibration -> release -> N short unbiased runs.

The mean drift <z(dt) - z(0)> over the swarm estimates the (projected) downhill direction used to evolve
the string. Returns the drift plus per-swarm start/end CV vectors (for diagnostics and FES seeding).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cv import CVSet
from .engines.base import MDEngine


@dataclass
class SwarmResult:
    drift: np.ndarray          # mean (z_end - z_start), periodic-aware (nCV,)
    z_start: np.ndarray        # per-swarm start CV (n_used, nCV)
    z_end: np.ndarray          # per-swarm end CV (n_used, nCV)
    equil_state: object        # engine state after restrained equilibration (seeds next iteration)
    n_used: int
    n_rejected: int


def run_swarm(engine: MDEngine, cvset: CVSet, center: np.ndarray, k,
              *, equil_steps: int, n_swarm: int, swarm_steps: int,
              base_seed: int, seed_state=None, drift_clip: float | None = None) -> SwarmResult:
    center = np.asarray(center, float)

    # 1. restrained equilibration onto the image
    if seed_state is not None:
        engine.load_state(seed_state)
    engine.set_restraints(center, k)
    engine.minimize()  # relax to the restrained center before MD (stability; avoids restraint kick)
    engine.thermalize(base_seed)
    if equil_steps > 0:
        engine.run(equil_steps)
    equil_state = engine.save_state()

    # Average restrained configurations as well as trajectory noise. Reusing one snapshot leaves
    # its configurational fluctuation in every trajectory, regardless of the swarm size.
    engine.clear_restraints()
    starts, ends = [], []
    n_rej = 0
    for j in range(n_swarm):
        engine.load_state(equil_state)
        engine.set_restraints(center, k)
        engine.thermalize(base_seed + 1 + j)
        if equil_steps > 0:
            engine.run(equil_steps)
        engine.clear_restraints()
        z0 = engine.cv()
        engine.run(swarm_steps)
        z1 = engine.cv()
        d = cvset.diff(z1, z0)
        if drift_clip is not None and np.linalg.norm(d) > drift_clip:
            n_rej += 1
            continue
        starts.append(z0)
        ends.append(z1)

    if not ends:  # all rejected -> zero drift (image held), surfaced via n_used==0
        return SwarmResult(np.zeros(len(cvset)), np.empty((0, len(cvset))),
                           np.empty((0, len(cvset))), equil_state, 0, n_rej)

    starts = np.asarray(starts)
    ends = np.asarray(ends)
    drift = cvset.diff(ends, starts).mean(axis=0)
    return SwarmResult(drift, starts, ends, equil_state, len(ends), n_rej)
