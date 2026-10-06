"""Trajectory + energy recording for production sampling (string / umbrella).

Every ``record_stride`` MD steps this records the full atomic coordinates (streamed to an AMBER NetCDF
trajectory, so memory stays flat over long runs) plus CV/window/step scalars. Optional energy events are
stored separately because reading OpenMM energy triggers an extra MLIP evaluation. Together they feed
(a) TS-structure extraction at the PMF barrier and (b) the committor shooting ensemble.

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
        self.energy_step: List[int] = []
        self.energy_window: List[int] = []
        self.cv: List[np.ndarray] = []
        self.step: List[int] = []
        self.window: List[int] = []
        self.n_frames = 0

    def record(self, engine, window: int = -1, step: Optional[int] = None,
               include_energy: bool = True) -> None:
        """Backward-compatible one-frame recording entry point."""
        if hasattr(engine, "record_observables"):
            snapshot = engine.record_observables(include_energy=include_energy)
        else:
            snapshot = {
                "positions": np.asarray(engine.get_positions(), float),
                "box": engine.get_box(),
                "cv": np.asarray(engine.cv(), float),
                "energy": float(engine.potential_energy()) if include_energy else None,
            }
        self.record_snapshot(snapshot, window=window, step=step, record_frame=True,
                             record_energy=include_energy)

    def record_snapshot(self, snapshot: dict, *, window: int = -1, step: Optional[int] = None,
                        record_frame: bool = True, record_energy: bool = False) -> None:
        """Consume one already-read state for any due coordinate and/or energy event."""
        step_i = int(self.n_frames if step is None else step)
        if record_frame:
            self.cv.append(np.asarray(snapshot["cv"], float))
            self.step.append(step_i)
            self.window.append(int(window))
            pos = np.asarray(snapshot["positions"], float)
            box = snapshot.get("box")
            if self.n_atoms and pos.ndim == 2 and pos.shape[1] == 3:
                self._write_frame(pos, None if box is None else np.asarray(box, float), step_i)
            self.n_frames += 1
        if record_energy:
            energy = snapshot.get("energy")
            if energy is None:
                raise ValueError("record_energy=True requires a snapshot containing energy")
            self.energy.append(float(energy))
            self.energy_step.append(step_i)
            self.energy_window.append(int(window))

    def _write_frame(self, pos_ang: np.ndarray, box_ang: Optional[np.ndarray], step: int) -> None:
        if self._traj is None:
            try:
                import netCDF4  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "coordinate recording requires netCDF4; ParmEd's scipy fallback is too slow for "
                    "production FES trajectories. Update the conda environment from environment.yml "
                    "(or environment-uma.yml) before running with fes.record_stride > 0."
                ) from exc
            from parmed.amber import NetCDFTraj
            self._traj = NetCDFTraj.open_new(str(self.nc_path), self.n_atoms, box=box_ang is not None)
        # ParmEd flushes after each add_coordinates/add_box call. Write through its netCDF4 handle and
        # flush once at close, avoiding two synchronous filesystem flushes per recorded frame.
        frame = self.n_frames
        box6 = None if box_ang is None else box6_from_vectors(box_ang)
        nc = self._traj._ncfile
        nc.variables["coordinates"][frame] = np.asarray(pos_ang, dtype=np.float32)
        if box6 is not None:
            nc.variables["cell_lengths"][frame] = np.asarray(box6[:3], float)
            nc.variables["cell_angles"][frame] = np.asarray(box6[3:], float)
        nc.variables["time"][frame] = float(step) * self.dt_ps

    def close(self) -> dict:
        """Flush the scalar series to npz, close the trajectory, and report what was written."""
        if self._traj is not None:
            self._traj.close()
        cv = np.asarray(self.cv, float) if self.cv else np.zeros((0, 0))
        from .fes import atomic_save_npz
        atomic_save_npz(
            self.npz_path,
            energy=np.asarray(self.energy, float),
            energy_step=np.asarray(self.energy_step, int),
            energy_window=np.asarray(self.energy_window, int),
            cv=cv,
            step=np.asarray(self.step, int),
            window=np.asarray(self.window, int),
        )
        return {"nc": str(self.nc_path) if self._traj is not None else None,
                "npz": str(self.npz_path), "n_frames": self.n_frames,
                "n_energy": len(self.energy)}
