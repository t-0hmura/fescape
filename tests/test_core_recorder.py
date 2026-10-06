"""Trajectory/energy recording plumbing — GPU- and OpenMM-free via the MockEngine.

MockEngine exposes no 3D coordinates or box, so the recorder writes only the scalar series (npz); the
DCD path is exercised separately in the OpenMM smoke tests."""
import builtins

import numpy as np
import pytest

from fescape.cv import CollectiveVariable, CVSet
from fescape.engines.mock import MockEngine, double_well
from fescape.recorder import TrajectoryRecorder
from fescape.string import String
from fescape import fes


def _engine():
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    return MockEngine(cvset, potential=double_well(5.0), z0=np.array([-1.0])), cvset


def test_recorder_scalar_series(tmp_path):
    engine, _ = _engine()
    rec = TrajectoryRecorder(tmp_path, prefix="t")
    for _ in range(5):
        engine.run(10)
        rec.record(engine, window=2)
    summary = rec.close()
    assert summary["n_frames"] == 5
    assert summary["nc"] is None                  # no 3D coords/box -> scalar series only
    d = np.load(summary["npz"])
    assert d["energy"].shape == (5,)
    assert d["cv"].shape == (5, 1)
    assert (d["window"] == 2).all()
    assert np.isfinite(d["energy"]).all()


def test_run_umbrella_records_every_stride(tmp_path):
    engine, cvset = _engine()
    centers = np.linspace(-1.0, 1.0, 4).reshape(-1, 1)
    string = String(centers)
    rec = TrajectoryRecorder(tmp_path, prefix="u")
    fes_kw = {"window_steps": 50, "window_equil_steps": 0, "record_stride": 10}
    fes.run_umbrella(engine, cvset, string, k=20.0, fes_kw=fes_kw, recorder=rec, logger=lambda *_: None)
    assert rec.n_frames == 4 * (50 // 10)         # 4 windows x 5 frames
    assert (np.asarray(rec.window) == np.repeat([0, 1, 2, 3], 5)).all()
    assert len(rec.energy) == 0                 # energy readback is explicit and default-off


def test_sample_record_and_energy_strides_are_independent(tmp_path):
    engine, cvset = _engine()
    string = String(np.array([[-1.0]]))
    rec = TrajectoryRecorder(tmp_path, prefix="events")
    samples = fes.run_umbrella(
        engine, cvset, string, k=20.0,
        fes_kw={"window_steps": 50, "window_equil_steps": 0,
                "sample_stride": 10, "record_stride": 25, "energy_stride": 20},
        recorder=rec, logger=lambda *_: None,
    )
    assert len(samples[0]) == 5                 # 10,20,30,40,50
    assert rec.n_frames == 2                    # 25,50
    assert rec.step == [25, 50]
    assert rec.energy_step == [20, 40, 50]      # final step is always represented


def test_run_umbrella_no_recorder_is_unchanged(tmp_path):
    engine, cvset = _engine()
    centers = np.linspace(-1.0, 1.0, 3).reshape(-1, 1)
    string = String(centers)
    samples = fes.run_umbrella(engine, cvset, string, k=20.0,
                               fes_kw={"window_steps": 40, "window_equil_steps": 0},
                               logger=lambda *_: None)
    assert len(samples) == 3 and all(s.shape[1] == 1 for s in samples)


def test_coordinate_recording_refuses_slow_scipy_fallback(tmp_path, monkeypatch):
    class CoordinateEngine:
        def potential_energy(self): return 0.0
        def cv(self): return np.array([0.0])
        def get_positions(self): return np.zeros((2, 3))
        def get_box(self): return np.eye(3) * 30.0

    real_import = builtins.__import__

    def missing_netcdf4(name, *args, **kwargs):
        if name == "netCDF4":
            raise ImportError("blocked by test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_netcdf4)
    rec = TrajectoryRecorder(tmp_path, n_atoms=2, prefix="coords")
    with pytest.raises(RuntimeError, match="coordinate recording requires netCDF4"):
        rec.record(CoordinateEngine())


def test_nonperiodic_coordinates_are_recorded_without_cell(tmp_path):
    pytest.importorskip('netCDF4')
    pytest.importorskip('parmed')
    from scipy.io import netcdf_file
    rec = TrajectoryRecorder(tmp_path, n_atoms=2, prefix='vacuum')
    xyz = np.array([[0.,0.,0.],[1.,0.,0.]])
    rec.record_snapshot(dict(positions=xyz, box=None, cv=np.empty(0), energy=None), step=0)
    result = rec.close()
    with netcdf_file(result['nc'], 'r', mmap=False) as nc:
        np.testing.assert_allclose(nc.variables['coordinates'][0], xyz)
        assert 'cell_lengths' not in nc.variables
