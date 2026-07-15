"""The string: M images in CV space, with periodic-aware reparametrization / smoothing / update.

Pure numpy. Periodicity is handled by ``periods`` (np.inf for non-periodic CVs, 2*pi for torsions):
operations are done in an *unwrapped* representation (each image placed on the shortest-path continuation
of the previous one) and periodic CVs are re-wrapped to their principal range at the end.
"""
from __future__ import annotations

import numpy as np


def _wrap(x: np.ndarray, periods: np.ndarray) -> np.ndarray:
    out = np.array(x, dtype=float)
    finite = np.isfinite(periods)
    if finite.any():
        p = periods[finite]
        out[..., finite] = (out[..., finite] + p / 2) % p - p / 2
    return out


def _diff(a: np.ndarray, b: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """a - b, periodic CVs taken along the shortest direction."""
    return _wrap(np.asarray(a, float) - np.asarray(b, float), periods)


class String:
    def __init__(self, images: np.ndarray, periods: np.ndarray | None = None):
        self.images = np.asarray(images, dtype=float)
        if self.images.ndim != 2:
            raise ValueError("images must be (M, nCV)")
        self.n_cv = self.images.shape[1]
        self.periods = (
            np.full(self.n_cv, np.inf) if periods is None else np.asarray(periods, float)
        )

    # --- construction ---------------------------------------------------------------------------
    @classmethod
    def linear(cls, z0: np.ndarray, z1: np.ndarray, n_images: int,
               periods: np.ndarray | None = None) -> "String":
        z0 = np.asarray(z0, float)
        z1 = np.asarray(z1, float)
        per = np.full(z0.shape[0], np.inf) if periods is None else np.asarray(periods, float)
        delta = _diff(z1, z0, per)  # shortest-path vector from z0 to z1
        t = np.linspace(0.0, 1.0, n_images)[:, None]
        images = z0[None, :] + t * delta[None, :]
        return cls(_wrap(images, per), per)

    @property
    def n_images(self) -> int:
        return self.images.shape[0]

    def copy(self) -> "String":
        return String(self.images.copy(), self.periods.copy())

    # --- unwrap / rewrap ------------------------------------------------------------------------
    def _unwrap(self) -> np.ndarray:
        out = np.empty_like(self.images)
        out[0] = self.images[0]
        for i in range(1, self.n_images):
            out[i] = out[i - 1] + _diff(self.images[i], self.images[i - 1], self.periods)
        return out

    # --- arc length -----------------------------------------------------------------------------
    def segment_lengths(self) -> np.ndarray:
        d = _diff(self.images[1:], self.images[:-1], self.periods)
        return np.linalg.norm(d, axis=1)

    def arc_length(self) -> float:
        return float(self.segment_lengths().sum())

    # --- reparametrize to equal arc length ------------------------------------------------------
    def reparametrize(self) -> "String":
        u = self._unwrap()
        seg = np.linalg.norm(np.diff(u, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        if total <= 1e-12:
            return self  # degenerate (all images coincide)
        targets = np.linspace(0.0, total, self.n_images)
        new = np.empty_like(u)
        for c in range(self.n_cv):
            new[:, c] = np.interp(targets, cum, u[:, c])
        # exact end points preserved
        new[0] = u[0]
        new[-1] = u[-1]
        self.images = _wrap(new, self.periods)
        return self

    # --- smoothing ------------------------------------------------------------------------------
    def smooth(self, a: float) -> "String":
        if a <= 0 or self.n_images < 3:
            return self
        u = self._unwrap()
        sm = u.copy()
        sm[1:-1] = (a / 2.0) * u[:-2] + (1.0 - a) * u[1:-1] + (a / 2.0) * u[2:]
        self.images = _wrap(sm, self.periods)
        return self

    # --- update from swarm drifts ---------------------------------------------------------------
    def update(self, drifts: np.ndarray, fix_endpoints: bool = True,
               max_step: float | None = None) -> "String":
        drifts = np.asarray(drifts, float)
        if drifts.shape != self.images.shape:
            raise ValueError("drifts shape must match images")
        if max_step is not None:
            norms = np.linalg.norm(drifts, axis=1, keepdims=True)
            scale = np.minimum(1.0, max_step / np.maximum(norms, 1e-12))
            drifts = drifts * scale
        new = self.images + drifts
        if fix_endpoints:
            new[0] = self.images[0]
            new[-1] = self.images[-1]
        self.images = _wrap(new, self.periods)
        return self

    # --- diagnostics ----------------------------------------------------------------------------
    def rms_displacement(self, other: "String") -> float:
        d = _diff(self.images, other.images, self.periods)
        return float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))

    def tangents(self) -> np.ndarray:
        """Unit tangent at each image (central differences, periodic-aware)."""
        u = self._unwrap()
        tan = np.zeros_like(u)
        tan[1:-1] = u[2:] - u[:-2]
        tan[0] = u[1] - u[0]
        tan[-1] = u[-1] - u[-2]
        n = np.linalg.norm(tan, axis=1, keepdims=True)
        return tan / np.maximum(n, 1e-12)

    def perpendicular_drift(self, drifts: np.ndarray) -> np.ndarray:
        """Component of each image's drift perpendicular to the local tangent (convergence metric)."""
        drifts = np.asarray(drifts, float)
        tan = self.tangents()
        para = np.sum(drifts * tan, axis=1, keepdims=True) * tan
        return drifts - para
