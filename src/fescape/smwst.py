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
        self.image_cvs = np.empty((0, len(cvset)), dtype=float)
        self.history: List[IterDiag] = []
    def max_swarm_steps(self) -> int:
        """MD-step budget for all iterations, including each trajectory's equilibration."""
        equil, swarm = int(self.sw["equil_steps"]), int(self.sw["swarm_steps"])
        return int(self.cfg["n_iterations"]) * len(self.string.images) * (
            equil + int(self.sw["n_swarm"]) * (equil + swarm))

    def _assert_optimizable(self) -> None:
        """Refuse to *optimize* a string that cannot move. Checked in run(), NOT in __init__: the umbrella
        stage legitimately constructs this runner for `initialize()` alone (chained restrained
        equilibration to seed the windows of a user-fixed path) and never iterates, so a 1-CV umbrella
        must keep working."""
        if len(self.cvset) < 2 and self.cfg["update_perp_only"]:
            raise ValueError(
                "a string/SMwST path optimization needs at least 2 collective variables, but "
                f"{len(self.cvset)} was declared. In a 1-D CV space the local tangent is a unit vector, so "
                "String.perpendicular_drift() = drift - (drift.t)t is IDENTICALLY ZERO: every iteration "
                "would apply a zero update and still satisfy smwst.converge_rms_cv, reporting a converged "
                "string that never moved and a PMF that is just the initial linear interpolation. "
                "Add a second CV (for a 2-step reaction, one per step), or use `fescape umbrella`, which "
                "is the correct tool for a PMF along a single fixed coordinate."
            )
        if int(self.cfg["n_iterations"]) < 1:
            raise ValueError(
                f"smwst.n_iterations must be >= 1 to optimize a string (got {self.cfg['n_iterations']}); "
                "0 would sample the initial interpolation and report it as an optimized path."
            )

    # --- initialization: chained restrained equilibration along the linear string ----------------
    def initialize(self, init_positions: np.ndarray) -> None:
        self.engine.set_positions(init_positions)
        minimize_steps = int(self.sw.get("minimize_steps", 0) or 0)
        method = str(self.sw.get("initialize_method", "steered_md")).lower()
        if method not in ("steered_md", "minimize"):
            raise ValueError(
                f"swarm.initialize_method={method!r} must be 'steered_md' or 'minimize'")
        if hasattr(self.engine, "set_force_debug_label"):
            self.engine.set_force_debug_label("initial")
        self.engine.minimize(minimize_steps)
        seed = int(self.cfg["seed"])
        states: List[object] = []
        achieved: List[np.ndarray] = []
        for i, center in enumerate(self.string.images):
            if hasattr(self.engine, "set_force_debug_label"):
                self.engine.set_force_debug_label(f"image_{i:04d}")
            try:
                if method == "minimize":
                    # Historical behavior, retained only for controlled comparisons. A local minimizer cannot
                    # represent a finite-temperature barrier ensemble and can fall off a barrier-center target.
                    self.engine.set_restraints(center, self.k)
                    self.engine.minimize(minimize_steps)
                    self.engine.thermalize(seed + i)
                else:
                    self._steer_restraint(center, seed + i)
                mean_cv = self._equilibrate_seed(
                    np.asarray(center, float), int(self.sw["equil_steps"]))
            except Exception as exc:
                raise RuntimeError(
                    f"image {i} (CV center {np.round(center, 3)}) diverged during the chained "
                    f"equilibration: {exc}. The initial string likely crosses a strained region — check "
                    f"the endpoint/intermediate structures and CV definitions (a high-energy intermediate "
                    f"forces a strained path), reduce engine.timestep_fs, increase swarm.steer_steps, "
                    f"or move the endpoint/window centers closer together."
                ) from exc
            states.append(self.engine.save_state())  # engine stays here -> next image chains from it
            achieved.append(mean_cv)
        self.image_states = states
        self.image_cvs = np.asarray(achieved, float)
        self.log(f"[init] {self.string.n_images} images equilibrated; "
                 f"arc length {self.string.arc_length():.3f}")

    def _steer_restraint(self, center: np.ndarray, seed: int) -> None:
        """Move the restrained CV target continuously from the current state to ``center`` at finite T."""
        n_steps = int(self.sw.get("steer_steps", 0) or 0)
        n_stages = int(self.sw.get("steer_stages", 1) or 1)
        if n_steps <= 0:
            raise ValueError("swarm.steer_steps must be positive for initialize_method='steered_md'")
        if n_stages <= 0 or n_stages > n_steps:
            raise ValueError(
                f"swarm.steer_stages must be in [1, steer_steps], got {n_stages} for {n_steps} steps")
        start = np.asarray(self.engine.cv(), float)
        delta = self.cvset.diff(np.asarray(center, float), start)
        self.engine.thermalize(seed)
        base, remainder = divmod(n_steps, n_stages)
        for stage in range(1, n_stages + 1):
            target = start + (stage / n_stages) * delta
            self.engine.set_restraints(target, self.k)
            self.engine.run(base + (1 if stage <= remainder else 0))
        # Keep the exact requested center active during the subsequent equilibration.
        self.engine.set_restraints(np.asarray(center, float), self.k)

    def _equilibrate_seed(self, center: np.ndarray, n_steps: int) -> np.ndarray:
        """Equilibrate at one center and return a periodic-aware mean CV, not a noisy final snapshot."""
        if n_steps <= 0:
            return np.asarray(self.engine.cv(), float)
        stride = int(self.sw.get("seed_check_stride", 50) or 0)
        if stride <= 0:
            raise ValueError("swarm.seed_check_stride must be positive")
        sampled = []
        done = 0
        while done < n_steps:
            chunk = min(stride, n_steps - done)
            self.engine.run(chunk)
            done += chunk
            sampled.append(np.asarray(self.engine.cv(), float))
        # Average wrapped deviations about the requested center so torsions around -pi/+pi do not cancel
        # to an artificial value near zero.
        deviation = self.cvset.diff(np.asarray(sampled, float), center)
        return center + np.mean(deviation, axis=0)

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
            if res.n_used == 0:
                raise RuntimeError(
                    f"string image {i}: no usable swarm trajectories; zero accepted samples "
                    "cannot establish zero drift or convergence")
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
        self._assert_optimizable()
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
        del last
        # report the iterations actually PERFORMED (len(history)), never a loop counter: a loop that never
        # entered would otherwise report "1 iteration" for zero work.
        return SMwSTResult(self.string, converged, len(self.history), self.history)
