"""MD engine interface.

The SMwST driver and the swarm/FES code talk to the engine only through this ABC, so the algorithm is
independent of OpenMM/DIMOS/etc. An engine is constructed knowing its ``CVSet`` and exposes the current
CV vector; positions at the interface are in ANGSTROM.

Lifecycle used by the driver:
    engine.set_positions(x); engine.minimize()
    # per image / iteration:
    engine.set_restraints(centers, k); engine.thermalize(seed); engine.run(equil_steps)
    state = engine.save_state()
    # per swarm:
    engine.load_state(state); engine.clear_restraints(); engine.thermalize(seed_s)
    z0 = engine.cv(); engine.run(swarm_steps); z1 = engine.cv()
"""
from __future__ import annotations

import abc
from typing import Any

import numpy as np

from ..cv import CVSet


class MDEngine(abc.ABC):
    def __init__(self, cvset: CVSet):
        self.cvset = cvset

    @property
    def n_cv(self) -> int:
        return len(self.cvset)

    @abc.abstractmethod
    def set_positions(self, positions_ang: np.ndarray) -> None:
        ...

    @abc.abstractmethod
    def get_positions(self) -> np.ndarray:
        """Return current positions (N,3) in Angstrom."""

    @abc.abstractmethod
    def minimize(self, steps: int = 0) -> None:
        ...

    @abc.abstractmethod
    def thermalize(self, seed: int) -> None:
        """(Re)assign random velocities from the Maxwell-Boltzmann distribution at the run T."""

    @abc.abstractmethod
    def set_restraints(self, centers: np.ndarray, k: float | np.ndarray) -> None:
        """Add or update harmonic restraints pulling each CV to ``centers`` with force constant ``k``
        (kcal/mol per CV-unit^2)."""

    @abc.abstractmethod
    def clear_restraints(self) -> None:
        ...

    @abc.abstractmethod
    def run(self, steps: int) -> None:
        ...

    @abc.abstractmethod
    def cv(self) -> np.ndarray:
        """Current CV vector (nCV,)."""

    # Optional readouts used by trajectory recording / committor analysis. Concrete engines override
    # them; the defaults keep older engines working (recording simply omits what it can't provide).
    def potential_energy(self) -> float:
        """Current potential energy in kcal/mol (np.nan if the engine does not expose it)."""
        return float("nan")

    def get_box(self):
        """Current periodic box vectors (3,3) in Angstrom, or None if non-periodic / unknown."""
        return None

    def set_box(self, box_ang) -> None:
        """Restore a cell; nonperiodic engines reject a nonempty cell."""
        if box_ang is not None:
            raise NotImplementedError("this engine does not support periodic cells")

    def record_observables(self, include_energy: bool = False) -> dict:
        """Return one recording snapshot; concrete engines can collapse backend state reads."""
        pos = np.asarray(self.get_positions(), float)
        cv = (self.cvset.value(pos, self.get_box()) if pos.ndim == 2 and pos.shape[-1] == 3 else self.cv())
        return {
            "positions": pos,
            "box": self.get_box(),
            "cv": np.asarray(cv, float),
            "energy": float(self.potential_energy()) if include_energy else None,
        }

    @abc.abstractmethod
    def save_state(self) -> Any:
        ...

    @abc.abstractmethod
    def load_state(self, state: Any) -> None:
        ...
