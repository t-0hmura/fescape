"""Collective variables.

Pure-numpy value computation (no OpenMM/torch dependency) so the CV/string/FES math is testable
standalone. OpenMM restraint *forces* for these CVs are built in ``engines/openmm_nnpmm.py`` from the
CV ``kind`` + ``atoms`` metadata (which knows OpenMM units); this module stays unit-simple:

    positions are (..., N, 3) in ANGSTROM; distance CVs return Angstrom, torsion CVs return RADIANS.

A CV accepts either a single frame ``(N, 3)`` or a stack of frames ``(T, N, 3)`` and returns a scalar
or a ``(T,)`` array respectively. This vectorization is used for swarm drifts and path-CV projection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

KINDS = ("distance", "distance_difference", "torsion", "coordination")


def _norm(v: np.ndarray) -> np.ndarray:
    return np.linalg.norm(v, axis=-1)


def _pair_dist(pos: np.ndarray, i: int, j: int) -> np.ndarray:
    """|r_i - r_j| over the leading (frame) axes. pos: (...,N,3) -> (...)."""
    return _norm(pos[..., i, :] - pos[..., j, :])


def _dihedral(pos: np.ndarray, i: int, j: int, k: int, l: int) -> np.ndarray:
    """Dihedral i-j-k-l in radians, in [-pi, pi], over leading frame axes."""
    b0 = pos[..., i, :] - pos[..., j, :]
    b1 = pos[..., k, :] - pos[..., j, :]
    b2 = pos[..., l, :] - pos[..., k, :]
    b1n = b1 / _norm(b1)[..., None]
    v = b0 - np.sum(b0 * b1n, axis=-1)[..., None] * b1n
    w = b2 - np.sum(b2 * b1n, axis=-1)[..., None] * b1n
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1n, v) * w, axis=-1)
    return np.arctan2(y, x)


@dataclass
class CollectiveVariable:
    """One collective variable.

    kind == "distance"            atoms = [(i, j)]
    kind == "distance_difference" atoms = [(a, b), (c, d)]  -> d(a,b) - d(c,d)
    kind == "torsion"             atoms = [(i, j, k, l)]
    kind == "coordination"        atoms = [(i, j), ...]  -> sum of rational switching fn over pairs
    """

    kind: str
    atoms: List[Tuple[int, ...]]
    name: str = ""
    # coordination switching-fn parameters (rational): s = sum (1-(r/r0)^n)/(1-(r/r0)^m)
    r0: float = 2.0
    nn: int = 6
    mm: int = 12
    # period for wrapping (radians for torsion); None for non-periodic CVs
    period: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown CV kind {self.kind!r}; expected one of {KINDS}")
        if self.kind == "torsion" and self.period is None:
            self.period = 2.0 * np.pi
        if not self.name:
            self.name = f"{self.kind}_{'_'.join(str(a) for tup in self.atoms for a in tup)}"

    @property
    def unit(self) -> str:
        return "rad" if self.kind == "torsion" else "Angstrom"

    def value(self, pos: np.ndarray) -> np.ndarray:
        pos = np.asarray(pos, dtype=float)
        if self.kind == "distance":
            (i, j), = self.atoms
            return _pair_dist(pos, i, j)
        if self.kind == "distance_difference":
            (a, b), (c, d) = self.atoms
            return _pair_dist(pos, a, b) - _pair_dist(pos, c, d)
        if self.kind == "torsion":
            (i, j, k, l), = self.atoms
            return _dihedral(pos, i, j, k, l)
        if self.kind == "coordination":
            s = np.zeros(pos.shape[:-2]) if pos.ndim > 2 else 0.0
            for (i, j) in self.atoms:
                r = _pair_dist(pos, i, j)
                x = np.maximum(r / self.r0, 1e-9)
                # rational switching function, with the standard l'Hopital-safe limit at x->1
                num = 1.0 - x ** self.nn
                den = 1.0 - x ** self.mm
                with np.errstate(divide="ignore", invalid="ignore"):
                    term = np.where(np.abs(den) < 1e-9, self.nn / self.mm, num / den)
                s = s + term
            return s
        raise AssertionError(self.kind)


class CVSet:
    """An ordered collection of CVs; maps a frame to a CV-space vector."""

    def __init__(self, cvs: Sequence[CollectiveVariable]):
        self.cvs: List[CollectiveVariable] = list(cvs)
        if not self.cvs:
            raise ValueError("CVSet needs at least one CV")

    def __len__(self) -> int:
        return len(self.cvs)

    @property
    def names(self) -> List[str]:
        return [c.name for c in self.cvs]

    @property
    def periods(self) -> np.ndarray:
        """Per-CV period (np.inf for non-periodic) for wrap-aware distances/diffs."""
        return np.array([c.period if c.period is not None else np.inf for c in self.cvs])

    def value(self, pos: np.ndarray) -> np.ndarray:
        """pos (N,3) -> (nCV,) ; pos (T,N,3) -> (T,nCV)."""
        cols = [c.value(pos) for c in self.cvs]
        return np.stack(cols, axis=-1)

    def diff(self, z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
        """z_a - z_b with periodic CVs wrapped into [-period/2, period/2]."""
        d = np.asarray(z_a, float) - np.asarray(z_b, float)
        per = self.periods
        finite = np.isfinite(per)
        if finite.any():
            p = per[finite]
            d[..., finite] = (d[..., finite] + p / 2) % p - p / 2
        return d

    def distance(self, z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
        """Euclidean distance in CV space, periodic-aware (over the last axis)."""
        return np.linalg.norm(self.diff(z_a, z_b), axis=-1)
