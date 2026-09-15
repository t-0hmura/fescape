"""Weighted TS configurations must retain the coordinate recording's own provenance and cells."""
import numpy as np
import pytest

from fescout import fes, tsextract
from fescout.cv import CVSet, CollectiveVariable


@pytest.fixture
def recorded_windows(tmp_path, monkeypatch):
    pytest.importorskip("parmed")
    from scipy.io import netcdf_file
    from fescout.recorder import box6_from_vectors

    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    centers = np.array([[0.0], [1.0]])
    cv = np.array([0.53, 0.1, 0.51, 0.45, 0.9, 0.55, 0.47, 0.52])[:, None]
    windows = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    steps = np.repeat([7, 14, 21, 28], 2)
    positions = np.arange(8 * 2 * 3, dtype="float32").reshape(8, 2, 3)
    boxes = np.array([[[10. + i, 0., 0.], [1. + i, 14. + i, 0.], [1., 2., 16. + i]]
                      for i in range(8)])
    cells = np.array([box6_from_vectors(box) for box in boxes])
    with netcdf_file(str(tmp_path / "umbrella.nc"), "w") as nc:
        nc.createDimension("frame", None)
        nc.createDimension("atom", 2)
        nc.createDimension("spatial", 3)
        nc.createVariable("coordinates", "f", ("frame", "atom", "spatial"))[:] = positions
        nc.createVariable("cell_lengths", "d", ("frame", "spatial"))[:] = cells[:, :3]
        nc.createVariable("cell_angles", "d", ("frame", "spatial"))[:] = cells[:, 3:]
    np.save(tmp_path / "string_final.npy", centers)
    np.savez(tmp_path / "umbrella.npz", cv=cv, window=windows, step=steps,
             sample_stride=3, record_stride=7)
    np.savez(tmp_path / "fes.npz", s=[0.0, 0.5, 1.0], F_s=[0.0, 4.0, 0.0],
             window_force_constants=[[2.0], [3.0]], kT=fes.KB_KCAL * 310.0,
             # These describe an unrelated PMF stream sampled every 3 steps. They must never be used
             # as indices into the coordinate stream sampled every 7 steps.
             sample_indices=[99, 77], sample_windows=[0, 1], **{"lambda": 0.8})
    groups = [np.flatnonzero(windows == i) for i in range(2)]
    retained_windows = np.array([0, 0, 0, 1, 1, 1])
    retained_local = np.array([1, 2, 3, 0, 1, 3])
    mapping = np.array([groups[w][i] for w, i in zip(retained_windows, retained_local)])
    weights = np.array([0.04, 0.08, 0.12, 0.16, 0.24, 0.36])
    calls = []

    def reweight(samples, actual_centers, k, actual_cvset, fes_kw=None):
        calls.append((samples, actual_centers, k, actual_cvset, fes_kw))
        for group, sample in zip(groups, samples):
            np.testing.assert_array_equal(sample, cv[group])
        np.testing.assert_array_equal(actual_centers, centers)
        assert actual_cvset is cvset
        assert fes_kw["temperature_K"] == pytest.approx(310.0)
        assert fes_kw["window_force_by_index"] == {0: [2.0], 1: [3.0]}
        return {"cv": cv[mapping], "sample_windows": retained_windows,
                "sample_indices": retained_local, "weights": weights}

    monkeypatch.setattr(fes, "reweight_umbrella_samples", reweight)
    # Isolate selection from the independently tested path-CV implementation.
    monkeypatch.setattr(fes, "path_cv", lambda z, *args: (np.asarray(z)[:, 0], None))
    return {"dir": tmp_path, "cvset": cvset, "positions": positions, "boxes": boxes,
            "mapping": mapping, "weights": weights, "windows": windows, "steps": steps,
            "calls": calls}


def _select(record, **kwargs):
    return tsextract.select_shooting_points(
        record["dir"], "umbrella", record["cvset"], reweight=True,
        **{"n_points": 99, "barrier_s": 0.5, "tol": 0.06, **kwargs})


def test_reweighted_rows_map_to_exact_recorded_frames_and_periodic_cells(recorded_windows):
    record = recorded_windows
    points = _select(record)
    assert len(record["calls"]) == 1
    assert [point["frame"] for point in points] == record["mapping"].tolist()
    np.testing.assert_allclose([p["weight"] for p in points], record["weights"])
    for point, frame in zip(points, record["mapping"]):
        np.testing.assert_array_equal(point["positions_ang"], record["positions"][frame])
        np.testing.assert_allclose(point["box_ang"], record["boxes"][frame], atol=1e-12)
        assert point["window"] == record["windows"][frame]
        assert point["step"] == record["steps"][frame]
        assert point["pool_size"] == 6
        assert point["pool_effective_samples"] == pytest.approx(1 / np.sum(record["weights"] ** 2))
        assert point["sampling_kT"] == pytest.approx(fes.KB_KCAL * 310.0)


def test_subset_is_uniform_without_replacement_and_keeps_importance_weights(recorded_windows,
                                                                           monkeypatch):
    record = recorded_windows
    rng_calls = []

    class UniformSubset:
        # Deliberately omit a p argument: weighted selection would double-use the importance weights.
        def choice(self, population, size, replace):
            np.testing.assert_array_equal(population, np.arange(6))
            assert size == 3
            assert replace is False
            return np.array([5, 1, 4])

    def random_generator(seed):
        rng_calls.append(seed)
        return UniformSubset()

    monkeypatch.setattr(np.random, "default_rng", random_generator)
    points = _select(record, n_points=3, seed=882)
    chosen = np.array([1, 4, 5])
    assert rng_calls == [882]
    assert [point["frame"] for point in points] == record["mapping"][chosen].tolist()
    expected = record["weights"][chosen] / record["weights"][chosen].sum()
    np.testing.assert_allclose([p["weight"] for p in points], expected)
    assert len({p["frame"] for p in points}) == 3
    assert not np.allclose(expected, 1 / 3)


def test_selection_seed_repeats_the_same_finite_configuration_ensemble(recorded_windows):
    first = _select(recorded_windows, n_points=3, seed=581)
    repeat = _select(recorded_windows, n_points=3, seed=581)
    assert [p["frame"] for p in first] == [p["frame"] for p in repeat]
    assert [p["weight"] for p in first] == [p["weight"] for p in repeat]


def test_ts_band_conditions_and_renormalizes_the_recorded_configuration_weights(recorded_windows):
    points = _select(recorded_windows, tol=0.025)
    # Of the retained CVs [.45, .55, .52, .53, .51, .47], only .52 and .51 are in this band.
    assert [point["frame"] for point in points] == [7, 2]
    np.testing.assert_allclose([point["weight"] for point in points], [1 / 3, 2 / 3])
    assert all(point["pool_size"] == 2 for point in points)
    assert all(point["pool_effective_samples"] == pytest.approx(1.8) for point in points)


def test_empty_narrow_ts_region_does_not_fall_back_to_nearest_frame(recorded_windows, monkeypatch):
    def unexpected_read(*args):
        raise AssertionError("no frames should be read when the requested TS region is empty")

    monkeypatch.setattr(tsextract, "_read_frames", unexpected_read)
    with pytest.raises(ValueError, match="no decorrelated recorded configurations"):
        _select(recorded_windows, barrier_s=0.501, tol=0.0001)


@pytest.mark.parametrize("name", ["umbrella.nc", "umbrella.npz", "fes.npz", "string_final.npy"])
def test_missing_stationary_recording_is_an_explicit_error(recorded_windows, name):
    (recorded_windows["dir"] / name).unlink()
    with pytest.raises(ValueError, match="needs stationary window recordings"):
        _select(recorded_windows)


def _replace_npz(path, *, drop=(), **replacements):
    with np.load(path) as saved:
        contents = {key: saved[key] for key in saved.files if key not in drop}
    contents.update(replacements)
    np.savez(path, **contents)


@pytest.mark.parametrize("key", ["window_force_constants", "kT", "lambda"])
def test_reweight_requires_saved_bias_and_temperature_metadata(recorded_windows, key):
    _replace_npz(recorded_windows["dir"] / "fes.npz", drop=[key])
    with pytest.raises(ValueError, match=f"lacks {key}"):
        _select(recorded_windows)
    assert recorded_windows["calls"] == []


@pytest.mark.parametrize("key", ["cv", "window", "step"])
def test_reweight_requires_recorded_row_provenance(recorded_windows, key):
    _replace_npz(recorded_windows["dir"] / "umbrella.npz", drop=[key])
    with pytest.raises(ValueError, match="cv, window and step provenance"):
        _select(recorded_windows)
    assert recorded_windows["calls"] == []


def test_missing_window_is_not_silently_reweighted_as_complete_sampling(recorded_windows):
    _replace_npz(recorded_windows["dir"] / "umbrella.npz", window=np.zeros(8, int))
    with pytest.raises(ValueError, match="all umbrella windows need coordinate recordings"):
        _select(recorded_windows)
    assert recorded_windows["calls"] == []


def test_nonstationary_or_duplicate_window_steps_are_rejected(recorded_windows):
    steps = recorded_windows["steps"].copy()
    steps[3] = steps[1]  # Repeated time within window 0, despite an interleaved recording.
    _replace_npz(recorded_windows["dir"] / "umbrella.npz", step=steps)
    with pytest.raises(ValueError, match="steps must increase"):
        _select(recorded_windows)
    assert recorded_windows["calls"] == []


@pytest.mark.parametrize("forces", [np.array([[2.0]]), np.array([2.0, 3.0]),
                                    np.array([[2.0, 4.0], [3.0, 5.0]])])
def test_force_table_must_cover_every_window_and_cv(recorded_windows, forces):
    _replace_npz(recorded_windows["dir"] / "fes.npz", window_force_constants=forces)
    with pytest.raises(ValueError, match="force"):
        _select(recorded_windows)
    assert recorded_windows["calls"] == []
