"""Per-window parallel driver logic (no GPU): GPU detection, worker clamping, sample collection with
hole-detection, and recording concatenation. The full subprocess+GPU path is validated on a cluster."""
import numpy as np
import pytest

from fescout import parallel as par


def test_detect_gpu_ids_from_env(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,5")
    assert par.detect_gpu_ids() == [2, 3, 5]
    assert par.detect_gpu_ids(max_per_node=2) == [2, 3]
    assert par.detect_gpu_ids(explicit=[0, 1]) == [0, 1]        # explicit wins over env


def test_resolve_workers_clamps_to_windows_and_gpus():
    cfg = {"fes": {"max_workers": 8, "gpu_ids": [0, 1, 2, 3], "max_workers_per_node": None}}
    assert par.resolve_workers(cfg, n_windows=6, logger=lambda *_: None) == (4, [0, 1, 2, 3])
    assert par.resolve_workers(cfg, n_windows=2, logger=lambda *_: None) == (2, [0, 1, 2, 3])
    cfg2 = {"fes": {"max_workers": 4, "gpu_ids": [0, 1], "max_workers_per_node": None}}
    assert par.resolve_workers(cfg2, n_windows=10, logger=lambda *_: None) == (2, [0, 1])


def test_collect_parallel_detects_a_missing_window(tmp_path):
    out = tmp_path / "d_umbrella"
    for i in (0, 1, 3):                              # window 2 deliberately missing
        w = out / "_windows" / f"window_{i:04d}"; w.mkdir(parents=True)
        from fescout.fes import atomic_save_npz
        atomic_save_npz(w / "samples.npz", samples=np.random.rand(50, 1), window=np.asarray(i))
    with pytest.raises(FileNotFoundError, match="cannot collect a PMF with a hole"):
        par.collect_parallel(out, n_windows=4, label="umbrella", topology="x.parm7",
                             record=False, logger=lambda *_: None)


def test_collect_parallel_returns_samples_in_window_order(tmp_path):
    out = tmp_path / "d_umbrella"
    from fescout.fes import atomic_save_npz
    for i in range(4):
        w = out / "_windows" / f"window_{i:04d}"; w.mkdir(parents=True)
        atomic_save_npz(w / "samples.npz", samples=np.full((10, 1), float(i)), window=np.asarray(i))
    samples, rec = par.collect_parallel(out, n_windows=4, label="umbrella", topology="x.parm7",
                                        record=False, logger=lambda *_: None)
    assert rec is None
    assert len(samples) == 4
    for i in range(4):
        assert np.allclose(samples[i], float(i))    # order preserved


def test_concat_recordings_merges_scalar_series_in_order(tmp_path):
    """The .npz scalar series (energy/cv/window) must concatenate in window order so frame_s / MBAR see
    one coherent stream. (.nc coordinate concat needs parmed NetCDF and is exercised on the cluster.)"""
    out = tmp_path / "d_umbrella"
    for i in range(3):
        w = out / "_windows" / f"window_{i:04d}"; w.mkdir(parents=True)
        np.savez(w / "rec.npz", energy=np.array([float(i)] * 5),
                 cv=np.full((5, 1), float(i)), window=np.array([i] * 5))
    # topology is only needed for the .nc path; none of these windows wrote rec.nc, so it is not opened
    rec = par._concat_recordings(out, n_windows=3, label="umbrella", topology="/nonexistent.parm7",
                                 logger=lambda *_: None)
    d = np.load(rec["npz"])
    assert list(d["window"]) == [0]*5 + [1]*5 + [2]*5
    assert rec["nc"] is None and rec["n_frames"] == 0
