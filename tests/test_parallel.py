"""Per-window parallel driver logic (no GPU): GPU detection, worker clamping, sample collection with
hole-detection, and recording concatenation. The full subprocess+GPU path is validated on a cluster."""
import hashlib

import numpy as np
import pytest

from fescout import parallel as par


def _prepared(out, n_windows=4):
    cfg = {
        "engine": {"mlip": "uma", "md_precision": "auto"},
        "smwst": {}, "swarm": {},
        "fes": {"window_steps": 40, "window_steps_by_index": None, "record_stride": 0},
        "cvs": [{"kind": "distance"}], "ml_region": [0], "restraint_force_k": 20.0,
        "reaction_path": {},
    }
    images = np.arange(n_windows, dtype=float).reshape(-1, 1)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "string_windows.npy", images)
    seeds = out / "_seeds"; seeds.mkdir()
    for i in range(n_windows):
        (seeds / f"state_{i:04d}.npz").touch()
    prep = {
        "generation": "test-generation",
        "fingerprint": par.expected_prep_fingerprint(cfg, out.parent, out),
        "n_windows": n_windows,
        "n_cv": 1,
        "centers": images.tolist(),
        "string_sha256": hashlib.sha256(np.ascontiguousarray(images).tobytes()).hexdigest(),
    }
    par._atomic_write_json(out / par.PREPARATION_FILE, prep)
    return cfg, prep, images


def _window_payload(out, cfg, prep, images, i, samples=None):
    from fescout.fes import atomic_save_npz
    w = out / "_windows" / f"window_{i:04d}"; w.mkdir(parents=True)
    arr = np.full((10, 1), float(i)) if samples is None else np.asarray(samples, float)
    atomic_save_npz(w / "samples.npz", samples=arr, window=np.asarray(i),
                    center=images[i], generation=np.asarray(prep["generation"]))
    par._atomic_write_json(w / par.WINDOW_DONE_FILE, {
        "generation": prep["generation"], "index": i, "center": images[i].tolist(),
        "requested_steps": cfg["fes"]["window_steps"],
        "completed_steps": cfg["fes"]["window_steps"],
        "sampling_fingerprint": par.window_sampling_fingerprint(cfg["fes"], i),
        "n_samples": len(arr), "n_cv": 1, "sample_stride": 4,
        "record_stride": 0, "energy_stride": 0, "n_frames": 0, "n_energy": 0,
    })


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


def test_array_worker_requires_one_scheduler_gpu_and_pins_logical_zero(monkeypatch):
    from fescout._window import _configure_array_gpu
    cfg = {"fes": {"max_workers": 1, "gpu_ids": None}}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    assert _configure_array_gpu(cfg) == "7"
    assert __import__("os").environ["FESCOUT_OPENMM_DEVICE_INDEX"] == "0"
    assert _configure_array_gpu({"fes": {"max_workers": 1, "gpu_ids": [0]}}) == "7"
    with pytest.raises(RuntimeError, match="gpu_ids omitted or \\[0\\]"):
        _configure_array_gpu({"fes": {"max_workers": 1, "gpu_ids": []}})
    with pytest.raises(RuntimeError, match="gpu_ids omitted or \\[0\\]"):
        _configure_array_gpu({"fes": {"max_workers": 1, "gpu_ids": [1]}})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    with pytest.raises(RuntimeError, match="exactly one"):
        _configure_array_gpu(cfg)
    with pytest.raises(RuntimeError, match="max_workers=1"):
        _configure_array_gpu({"fes": {"max_workers": 2, "gpu_ids": None}})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "3")
    assert _configure_array_gpu(cfg) == "3"
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "3,4")
    with pytest.raises(RuntimeError, match="exactly one"):
        _configure_array_gpu(cfg)


def test_window_retry_invalidates_old_marker_before_gpu_work(tmp_path):
    from fescout._window import _begin_window_attempt

    old = tmp_path / "_windows/window_0003/done.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"generation": "old"}')

    wdir, marker = _begin_window_attempt(tmp_path, 3)

    assert wdir == old.parent
    assert marker == old
    assert not marker.exists()


def test_preparation_fingerprint_ignores_fes_but_accepts_legacy_identity(tmp_path):
    out = tmp_path / "d_umbrella"
    cfg, prep, _images = _prepared(out)
    changed_analysis = {
        **cfg,
        "fes": {**cfg["fes"], "n_bins_s": 99, "min_neighbor_overlap": 0.20},
    }
    assert par.expected_prep_fingerprint(cfg, out.parent, out) == \
        par.expected_prep_fingerprint(changed_analysis, out.parent, out)
    changed_seed = {**cfg, "swarm": {"steer_steps": 999}}
    assert par.expected_prep_fingerprint(cfg, out.parent, out) != \
        par.expected_prep_fingerprint(changed_seed, out.parent, out)

    accepted = par.expected_prep_fingerprints(cfg, out.parent, out)
    assert len(accepted) == 2
    prep["fingerprint"] = accepted[1]
    par._atomic_write_json(out / par.PREPARATION_FILE, prep)
    loaded = par.load_preparation(out, expected_fingerprint=accepted)
    assert loaded["generation"] == prep["generation"]
    assert loaded["fingerprint"] == accepted[0]
    assert __import__("json").loads(
        (out / par.PREPARATION_FILE).read_text())["fingerprint"] == accepted[0]


def test_per_window_sampling_fingerprint_targets_only_changed_window(tmp_path):
    out = tmp_path / "d_umbrella"
    cfg, prep, images = _prepared(out)
    for i in range(4):
        _window_payload(out, cfg, prep, images, i)

    analysis_only = {**cfg, "fes": {**cfg["fes"], "n_bins_s": 80}}
    samples, _ = par.collect_parallel(
        out, 4, "umbrella", "x.parm7", False, cfg=analysis_only, logger=lambda *_: None)
    assert len(samples) == 4

    extended = {
        **cfg,
        "fes": {**cfg["fes"], "window_steps_by_index": {2: 80}},
    }
    for i in (0, 1, 3):
        marker = __import__("json").loads(
            (out / f"_windows/window_{i:04d}/done.json").read_text())
        assert marker["sampling_fingerprint"] == \
            par.window_sampling_fingerprint(extended["fes"], i)
    with pytest.raises(RuntimeError, match="window 2 completion marker is stale"):
        par.collect_parallel(
            out, 4, "umbrella", "x.parm7", False, cfg=extended, logger=lambda *_: None)


def test_collect_parallel_detects_a_missing_window(tmp_path):
    out = tmp_path / "d_umbrella"
    cfg, prep, images = _prepared(out)
    for i in (0, 1, 3):                              # window 2 deliberately missing
        _window_payload(out, cfg, prep, images, i, np.random.rand(50, 1))
    with pytest.raises(FileNotFoundError, match="completion markers"):
        par.collect_parallel(out, n_windows=4, label="umbrella", topology="x.parm7",
                             record=False, cfg=cfg, logger=lambda *_: None)


def test_collect_parallel_returns_samples_in_window_order(tmp_path):
    out = tmp_path / "d_umbrella"
    cfg, prep, images = _prepared(out)
    for i in range(4):
        _window_payload(out, cfg, prep, images, i)
    samples, rec = par.collect_parallel(out, n_windows=4, label="umbrella", topology="x.parm7",
                                        record=False, cfg=cfg, logger=lambda *_: None)
    assert rec is None
    assert len(samples) == 4
    for i in range(4):
        assert np.allclose(samples[i], float(i))    # order preserved


def test_collect_parallel_rejects_a_stale_generation(tmp_path):
    out = tmp_path / "d_umbrella"
    cfg, prep, images = _prepared(out)
    for i in range(4):
        _window_payload(out, cfg, prep, images, i)
    marker = out / "_windows/window_0002" / par.WINDOW_DONE_FILE
    stale = __import__("json").loads(marker.read_text())
    stale["generation"] = "old"
    par._atomic_write_json(marker, stale)
    with pytest.raises(RuntimeError, match="stale"):
        par.collect_parallel(out, 4, "umbrella", "x.parm7", False, cfg=cfg,
                             logger=lambda *_: None)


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
