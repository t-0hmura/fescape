"""SMwST driver: the iteration loop tying engine + swarm + string together.

Per iteration, every image runs a restrained equilibration + a swarm; the mean drifts evolve the string,
which is then reparametrized to equal arc length and smoothed. Convergence = RMS image displacement in CV
space below a threshold for `converge_patience` consecutive iterations.

Per-image configurations ("replicas") are carried across iterations via engine states, so each image keeps
its own relaxed environment. They are initialized by *chained* restrained equilibration: starting from the
reactant configuration, drag the system along the string by pulling each image's CVs to its center in turn.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from .cv import CVSet
from .engine_defaults import SMWST_KW, SWARM_KW, merged
from .engines.base import MDEngine
from .string import String
from .swarm import run_swarm


@dataclass
class IterDiag:
    iteration: int
    rms_cv: float
    perp_drift: float
    max_drift: float
    arc_length: float
    n_rejected: int


@dataclass
class SMwSTResult:
    string: String
    converged: bool
    n_iterations: int
    history: List[IterDiag] = field(default_factory=list)


class SMwSTRunner:
    def __init__(self, engine: MDEngine, cvset: CVSet, string: String, *,
                 k, swarm_kw: dict | None = None, smwst_kw: dict | None = None,
                 outdir: Optional[str | Path] = None, logger: Callable[[str], None] = print):
        self.engine = engine
        self.cvset = cvset
        self.string = string
        self.k = k
        self.sw = merged(SWARM_KW, swarm_kw)
        self.cfg = merged(SMWST_KW, smwst_kw)
        self.outdir = Path(outdir) if outdir else None
        if self.outdir:
            self.outdir.mkdir(parents=True, exist_ok=True)
        self.log = logger
        self.image_states: List[object] = []
        self.history: List[IterDiag] = []

    # --- initialization: chained restrained equilibration along the linear string ----------------
    def initialize(self, init_positions: np.ndarray) -> None:
        self.engine.set_positions(init_positions)
        self.engine.minimize(self.sw.get("minimize_steps", 0) or 0)
        seed = int(self.cfg["seed"])
        states: List[object] = []
        for i, center in enumerate(self.string.images):
            self.engine.set_restraints(center, self.k)
            # relax into the restrained CV center BEFORE MD, so applying a restraint far from the current
            # geometry (e.g. dragging the first image onto its target) doesn't kick the integrator -> NaN
            try:
                self.engine.minimize()
                self.engine.thermalize(seed + i)
                if self.sw["equil_steps"] > 0:
                    self.engine.run(self.sw["equil_steps"])
            except Exception as exc:
                raise RuntimeError(
                    f"image {i} (CV center {np.round(center, 3)}) diverged during the chained "
                    f"equilibration: {exc}. The initial string likely crosses a strained region — check "
                    f"the endpoint/intermediate structures and CV definitions (a high-energy intermediate "
                    f"forces a strained path), reduce engine.timestep_fs, or raise swarm.minimize_steps."
                ) from exc
            states.append(self.engine.save_state())  # engine stays here -> next image chains from it
        self.image_states = states
        self.log(f"[init] {self.string.n_images} images equilibrated; "
                 f"arc length {self.string.arc_length():.3f}")

    # --- one SMwST iteration ---------------------------------------------------------------------
    def iterate_once(self, it: int) -> IterDiag:
        M = self.string.n_images
        drifts = np.zeros((M, len(self.cvset)))
        n_rej = 0
        for i in range(M):
            seed = int(self.cfg["seed"]) + it * 100_003 + i * 101
            res = run_swarm(
                self.engine, self.cvset, self.string.images[i], self.k,
                equil_steps=self.sw["equil_steps"], n_swarm=self.sw["n_swarm"],
                swarm_steps=self.sw["swarm_steps"], base_seed=seed,
                seed_state=self.image_states[i] if self.image_states else None,
                drift_clip=self.sw["drift_clip"],
            )
            self.image_states[i] = res.equil_state
            drifts[i] = res.drift
            n_rej += res.n_rejected

        old = self.string.copy()
        perp = self.string.perpendicular_drift(drifts)
        update_vec = perp if self.cfg["update_perp_only"] else drifts
        self.string.update(update_vec, fix_endpoints=self.cfg["fix_endpoints"])
        if self.cfg["reparametrize"]:
            self.string.reparametrize()
        self.string.smooth(self.cfg["smooth_param"])

        diag = IterDiag(
            iteration=it,
            rms_cv=self.string.rms_displacement(old),
            perp_drift=float(np.sqrt(np.mean(np.sum(perp ** 2, axis=1)))),
            max_drift=float(np.max(np.linalg.norm(drifts, axis=1))),
            arc_length=self.string.arc_length(),
            n_rejected=n_rej,
        )
        self.history.append(diag)
        if self.outdir and (it % self.cfg["checkpoint_every"] == 0):
            np.save(self.outdir / f"string_iter_{it:04d}.npy", self.string.images)
        return diag

    # --- full run --------------------------------------------------------------------------------
    def run(self, init_positions: Optional[np.ndarray] = None) -> SMwSTResult:
        if init_positions is not None or not self.image_states:
            if init_positions is None:
                raise ValueError("initialize() needs init_positions on first run")
            self.initialize(init_positions)

        below = 0
        converged = False
        last = 0
        for it in range(self.cfg["n_iterations"]):
            last = it
            d = self.iterate_once(it)
            self.log(f"[iter {it:3d}] rms_cv={d.rms_cv:.4f} perp={d.perp_drift:.4f} "
                     f"max_drift={d.max_drift:.4f} arc={d.arc_length:.3f} rej={d.n_rejected}")
            below = below + 1 if d.rms_cv < self.cfg["converge_rms_cv"] else 0
            if below >= self.cfg["converge_patience"]:
                converged = True
                self.log(f"[converged] after {it + 1} iterations (rms_cv < "
                         f"{self.cfg['converge_rms_cv']} x{self.cfg['converge_patience']})")
                break

        if self.outdir:
            np.save(self.outdir / "string_final.npy", self.string.images)
            with open(self.outdir / "smwst_history.json", "w") as fh:
                json.dump([d.__dict__ for d in self.history], fh, indent=2)
        return SMwSTResult(self.string, converged, last + 1, self.history)
