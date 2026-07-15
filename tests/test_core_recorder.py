"""Trajectory/energy recording plumbing — GPU- and OpenMM-free via the MockEngine.

MockEngine exposes no 3D coordinates or box, so the recorder writes only the scalar series (npz); the
DCD path is exercised separately in the OpenMM smoke tests."""
import numpy as np

from fescout.cv import CollectiveVariable, CVSet
from fescout.engines.mock import MockEngine, double_well
from fescout.recorder import TrajectoryRecorder
from fescout.string import String
from fescout import fes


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


def test_run_umbrella_no_recorder_is_unchanged(tmp_path):
    engine, cvset = _engine()
    centers = np.linspace(-1.0, 1.0, 3).reshape(-1, 1)
    string = String(centers)
    samples = fes.run_umbrella(engine, cvset, string, k=20.0,
                               fes_kw={"window_steps": 40, "window_equil_steps": 0},
                               logger=lambda *_: None)
    assert len(samples) == 3 and all(s.shape[1] == 1 for s in samples)
