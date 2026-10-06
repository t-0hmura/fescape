"""Toy analytic engine for testing the SMwST + FES machinery without OpenMM/GPU.

Runs overdamped (Brownian) Langevin dynamics *directly in CV space* on a known model free-energy
surface, with optional harmonic restraints. Because the analytic surface is known, tests can assert
that (a) the string converges onto the minimum free-energy path and (b) the FES estimator recovers the
known barrier. Reduced units: kT = 1, so energies/barriers are in units of kT.

Integrator:  z_{n+1} = z_n - (D dt)(gradV + k(z - center)) + sqrt(2 D dt) N(0, 1)
The short-time mean drift is -(D dt) gradV (downhill), exactly what SMwST uses to bend the string.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..cv import CVSet
from .base import MDEngine


def double_well(barrier: float = 6.0, k_perp: float = 8.0) -> tuple[Callable, Callable]:
    """Separable surface: double well along CV0 (minima at +-1, barrier `barrier` at 0),
    harmonic in the remaining CVs. MFEP is the straight segment between the two wells."""
    a = barrier  # V0 = a (z0^2 - 1)^2 has maxima a at z0=0, minima 0 at z0=+-1

    def V(z: np.ndarray) -> float:
        z = np.atleast_1d(z)
        e = a * (z[0] ** 2 - 1.0) ** 2
        if z.shape[0] > 1:
            e = e + 0.5 * k_perp * np.sum(z[1:] ** 2)
        return float(e)

    def gradV(z: np.ndarray) -> np.ndarray:
        z = np.atleast_1d(z)
        g = np.zeros_like(z)
        g[0] = a * 2.0 * (z[0] ** 2 - 1.0) * 2.0 * z[0]
        if z.shape[0] > 1:
            g[1:] = k_perp * z[1:]
        return g

    return V, gradV


def curved_channel(barrier: float = 6.0, k_perp: float = 8.0, curve: float = 0.8):
    """Double well whose low-energy channel curves: minimum-energy path follows
    z1 = curve*(z0^2 - 1). A straight initial string must bend onto it -> exercises reparametrization
    and the perpendicular-drift convergence metric."""
    a = barrier

    def V(z):
        z = np.atleast_1d(z)
        e = a * (z[0] ** 2 - 1.0) ** 2
        if z.shape[0] > 1:
            e = e + 0.5 * k_perp * (z[1] - curve * (z[0] ** 2 - 1.0)) ** 2
            if z.shape[0] > 2:
                e = e + 0.5 * k_perp * np.sum(z[2:] ** 2)
        return float(e)

    def gradV(z):
        z = np.atleast_1d(z)
        g = np.zeros_like(z)
        d = 2.0 * a * (z[0] ** 2 - 1.0) * 2.0 * z[0]
        if z.shape[0] > 1:
            r = z[1] - curve * (z[0] ** 2 - 1.0)
            d += k_perp * r * (-curve * 2.0 * z[0])
            g[1] = k_perp * r
            if z.shape[0] > 2:
                g[2:] = k_perp * z[2:]
        g[0] = d
        return g

    return V, gradV


class MockEngine(MDEngine):
    def __init__(self, cvset: CVSet, potential=None, D: float = 1.0, dt: float = 5e-3,
                 z0: np.ndarray | None = None):
        super().__init__(cvset)
        V, gradV = potential if potential is not None else double_well()
        self._V = V
        self._gradV = gradV
        self.D = D
        self.dt = dt
        self.z = np.zeros(self.n_cv) if z0 is None else np.asarray(z0, float).copy()
        self._centers: np.ndarray | None = None
        self._k: np.ndarray | float = 0.0
        self._rng = np.random.default_rng(0)

    # MDEngine interface (positions == CV vector for the toy) -------------------------------------
    def set_positions(self, positions_ang: np.ndarray) -> None:
        self.z = np.asarray(positions_ang, float).reshape(-1)[: self.n_cv].copy()

    def get_positions(self) -> np.ndarray:
        return self.z.copy()

    def set_cv(self, z: np.ndarray) -> None:
        self.z = np.asarray(z, float).copy()

    def minimize(self, steps: int = 0) -> None:
        for _ in range(max(steps, 200)):
            g = self._gradV(self.z) + self._restraint_grad()
            self.z = self.z - 0.01 * g
            if np.linalg.norm(g) < 1e-6:
                break

    def thermalize(self, seed: int) -> None:
        self._rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)

    def set_restraints(self, centers: np.ndarray, k) -> None:
        self._centers = np.asarray(centers, float).copy()
        self._k = k

    def clear_restraints(self) -> None:
        self._centers = None
        self._k = 0.0

    def _restraint_grad(self) -> np.ndarray:
        if self._centers is None:
            return np.zeros(self.n_cv)
        return np.asarray(self._k) * (self.z - self._centers)

    def run(self, steps: int) -> None:
        s = np.sqrt(2.0 * self.D * self.dt)
        for _ in range(int(steps)):
            g = self._gradV(self.z) + self._restraint_grad()
            self.z = self.z - self.D * self.dt * g + s * self._rng.standard_normal(self.n_cv)

    def cv(self) -> np.ndarray:
        return self.z.copy()

    def potential_energy(self) -> float:
        return float(self._V(self.z))

    def save_state(self):
        return (self.z.copy(), self._rng.bit_generator.state)

    def load_state(self, state) -> None:
        z, rng_state = state
        self.z = z.copy()
        self._rng.bit_generator.state = rng_state

    # test helper
    def potential(self, z: np.ndarray) -> float:
        return self._V(z)
