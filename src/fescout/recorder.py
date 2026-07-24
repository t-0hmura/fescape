"""Trajectory + energy recording for production sampling (string / umbrella).

Every ``record_stride`` MD steps this records the full atomic coordinates (streamed to an AMBER NetCDF
trajectory, so memory stays flat over long runs) plus a scalar series (potential energy, CV vector,
window index) to a compact ``.npz``. Together they feed (a) TS-structure extraction at the PMF barrier
and (b) the committor shooting ensemble.

AMBER NetCDF is used (via ParmEd) rather than DCD because the rest of the toolchain is AMBER-based:
ParmEd reads the trajectory straight back (``prmtop`` + ``.nc``) for single-frame TS extraction, and it
streams frames without holding the whole trajectory in memory. Engines that do not expose 3D coordinates
+ a box (e.g. the toy MockEngine) record only the scalar series.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


def box6_from_vectors(bv: np.ndarray) -> List[float]:
    """[a, b, c, alpha, beta, gamma] (Angstrom / deg) from a 3x3 box-vector matrix (triclinic-safe)."""
    a, b, c = np.asarray(bv[0]), np.asarray(bv[1]), np.asarray(bv[2])
    la, lb, lc = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(c))
    _ac = lambda x: float(np.degrees(np.arccos(np.clip(x, -1.0, 1.0))))  # clip: fp roundoff can push |cos|>1 -> NaN
    al = _ac(np.dot(b, c) / (lb * lc))
    be = _ac(np.dot(a, c) / (la * lc))
    ga = _ac(np.dot(a, b) / (la * lb))
    return [la, lb, lc, al, be, ga]


class TrajectoryRecorder:
    """Stream coordinates to ``<prefix>.nc`` (AMBER NetCDF) and energy/CV/window to ``<prefix>.npz``."""

    def __init__(self, outdir, n_atoms: Optional[int] = None, dt_ps: float = 0.001,
                 prefix: str = "production"):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.n_atoms = n_atoms
        self.dt_ps = float(dt_ps)
        self.nc_path = self.outdir / f"{prefix}.nc"
        self.npz_path = self.outdir / f"{prefix}.npz"
        self._traj = None
        self.energy: List[float] = []
        self.cv: List[np.ndarray] = []
        self.window: List[int] = []
        self.n_frames = 0

    def record(self, engine, window: int = -1) -> None:
        """Append one frame: energy + CV + window (always), coordinates (when 3D coords + box exist)."""
        self.energy.append(float(engine.potential_energy()))
        self.cv.append(np.asarray(engine.cv(), float))
        self.window.append(int(window))
        pos = np.asarray(engine.get_positions(), float)
        box = engine.get_box()
        if self.n_atoms and pos.ndim == 2 and pos.shape[1] == 3 and box is not None:
            self._write_frame(pos, np.asarray(box, float))
        self.n_frames += 1

    def _write_frame(self, pos_ang: np.ndarray, box_ang: np.ndarray) -> None:
        from parmed.amber import NetCDFTraj
        if self._traj is None:
            self._traj = NetCDFTraj.open_new(str(self.nc_path), self.n_atoms, box=True)
        self._traj.add_coordinates(pos_ang)
        self._traj.add_box(box6_from_vectors(box_ang))

    def close(self) -> dict:
        """Flush the scalar series to npz, close the trajectory, and report what was written."""
        if self._traj is not None:
            self._traj.close()
        cv = np.asarray(self.cv, float) if self.cv else np.zeros((0, 0))
        np.savez(self.npz_path, energy=np.asarray(self.energy, float), cv=cv,
                 window=np.asarray(self.window, int))
        return {"nc": str(self.nc_path) if self._traj is not None else None,
                "npz": str(self.npz_path), "n_frames": self.n_frames}
