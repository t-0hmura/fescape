"""FES recovery on the toy double well (requires pymbar).

The mock engine samples Boltzmann at kT = 1 (reduced units), so we set the FES temperature to make
kB*T = 1 and check the recovered 1D PMF barrier matches the known double-well barrier height."""
import numpy as np
import pytest

from fescape.cv import CollectiveVariable, CVSet
from fescape.engines.mock import MockEngine, double_well
from fescape.string import String
from fescape import fes

pytest.importorskip("pymbar")

KT1_TEMP = 1.0 / fes.KB_KCAL  # temperature giving kB*T = 1 reduced unit


def test_umbrella_mbar_recovers_barrier():
    barrier = 5.0
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    engine = MockEngine(cvset, potential=double_well(barrier=barrier), dt=5e-3,
                        z0=np.array([-1.0]))
    # umbrella windows spanning both wells and the barrier
    centers = np.linspace(-1.3, 1.3, 15).reshape(-1, 1)
    string = String(centers)
    k = 25.0
    fes_kw = {"temperature_K": KT1_TEMP, "window_steps": 12000,
              "window_equil_steps": 2000, "n_bins_s": 20}
    samples = fes.run_umbrella(engine, cvset, string, k=k, fes_kw=fes_kw, logger=lambda *_: None)
    out = fes.fes_mbar(samples, centers, k, cvset, fes_kw=fes_kw)
    F = out["F_s"]
    assert out["overlap_matrix"].shape == (len(centers), len(centers))
    assert out["adjacent_overlap"].shape == (len(centers) - 1,)
    assert np.all(out["n_samples_uncorrelated"] <= out["n_samples_raw"])
    barrier_recovered = np.nanmax(F) - np.nanmin(F)
    assert barrier - 1.7 < barrier_recovered < barrier + 1.7, f"barrier={barrier_recovered}"
    # barrier should sit near the middle of the path (s ~ 0.5)
    s_at_max = out["s"][np.nanargmax(F)]
    assert 0.3 < s_at_max < 0.7


def test_1d_pmf_empty_sbins_no_keyerror():
    """Sparse window coverage leaves some path-CV s-bins empty; the 1D PMF must NaN them rather than
    raise pymbar's KeyError (regression: the AVE reaction FES crashed on KeyError at an empty s-bin)."""
    rng = np.random.default_rng(1)
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    centers = np.linspace(-1.3, 1.3, 6).reshape(-1, 1)              # only 6 windows
    samples = [c + 0.05 * rng.standard_normal((200, 1)) for c in centers]  # tight -> gaps in s
    out = fes.fes_mbar(samples, centers, 25.0, cvset,
                       fes_kw={"temperature_K": KT1_TEMP, "n_bins_s": 60})  # 60 bins >> 6 windows
    F = out["F_s"]
    assert np.isnan(F).any() and np.isfinite(F).any()              # empty bins NaN, sampled bins finite
    assert np.isfinite(np.nanmax(F) - np.nanmin(F))                # barrier still computable
    assert F.shape == out["s"].shape == out["dF_s"].shape


def test_2d_fes_diagonal_path_no_keyerror(tmp_path):
    """A 2-CV path populates only a diagonal band; the 2D FES must fill empty corner bins with NaN
    instead of raising pymbar's KeyError (regression for the 'returning 1D PMF only' degradation)."""
    rng = np.random.default_rng(0)
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="cv0"),
                   CollectiveVariable("distance", [(2, 3)], name="cv1")])
    centers = np.linspace([-1.3, 1.3], [1.3, -1.3], 8)        # diagonal reaction path
    samples = [c + 0.12 * rng.standard_normal((300, 2)) for c in centers]
    out = fes.fes_mbar(samples, centers, 30.0, cvset,
                       fes_kw={"temperature_K": KT1_TEMP, "n_bins_s": 16})
    assert "F_z" in out, "2D FES (F_z) missing — the histogram path silently fell back to 1D"
    Fz = out["F_z"]
    assert Fz.shape == (40, 40)
    assert np.isnan(Fz).any() and np.isfinite(Fz).any()       # empty corners NaN, populated band finite
    assert np.nanmin(Fz) == pytest.approx(0.0, abs=1e-6)      # from-lowest reference
    assert out["z_grid"].shape == (2, 40)

    from fescape.analysis import save_results
    save_results(tmp_path, centers, out)
    with np.load(tmp_path / "fes.npz") as saved:
        np.testing.assert_allclose(saved["z_grid"], out["z_grid"])


def test_forward_barrier_uses_only_the_reactant_side_basin():
    from fescape.analysis import forward_barrier

    # The product is lower than the reactant: full range is 5, but the forward barrier is 5 - 2 = 3.
    assert forward_barrier(np.array([2.0, 5.0, 0.0])) == pytest.approx(3.0)


def test_path_cv_matches_index_form_for_equally_spaced_images():
    """Arc-length labels reduce to the plain Branduardi index form when spacing is uniform, so the change
    is backward compatible for every existing equally spaced string."""
    from fescape.cv import CollectiveVariable, CVSet
    from fescape.fes import path_cv
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="a"),
                   CollectiveVariable("distance", [(2, 3)], name="b")])
    M = 9
    images = np.column_stack([np.linspace(0.0, 4.0, M), np.zeros(M)])   # uniform spacing
    z = np.array([[0.3, 0.1], [2.0, -0.2], [3.7, 0.05]])
    lam = 1.0 / (4.0 / (M - 1)) ** 2
    s, _ = path_cv(z, images, lam, cvset)

    d2 = np.sum(cvset.diff(z[:, None, :], images) ** 2, axis=-1)
    w = np.exp(-lam * (d2 - d2.min(axis=-1, keepdims=True)))
    s_index = (w @ np.arange(M)) / w.sum(axis=-1) / (M - 1)
    np.testing.assert_allclose(s, s_index, atol=1e-12)


def test_path_cv_is_invariant_to_refining_windows_on_the_same_path():
    """The property TS-region refinement depends on: adding images along the SAME geometric path must not
    move a configuration's s. Index labels fail this; arc-length labels pass it."""
    from fescape.cv import CollectiveVariable, CVSet
    from fescape.fes import path_cv
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="a"),
                   CollectiveVariable("distance", [(2, 3)], name="b")])
    coarse_x = np.linspace(0.0, 4.0, 9)
    # same straight path, but densely sampled in the middle third (a refined barrier region)
    dense_x = np.unique(np.concatenate([coarse_x, np.linspace(1.5, 2.5, 9)]))
    coarse = np.column_stack([coarse_x, np.zeros(len(coarse_x))])
    dense = np.column_stack([dense_x, np.zeros(len(dense_x))])
    z = np.array([[0.5, 0.0], [2.0, 0.0], [3.5, 0.0]])
    lam = 60.0                      # tight enough that s tracks arc position closely
    s_coarse, _ = path_cv(z, coarse, lam, cvset)
    s_dense, _ = path_cv(z, dense, lam, cvset)
    np.testing.assert_allclose(s_coarse, s_dense, atol=0.02)
    np.testing.assert_allclose(s_coarse, [0.125, 0.5, 0.875], atol=0.02)


def test_path_cv_zeta_keeps_the_stabilization_offset():
    """zeta = -(1/lam) log sum_k exp(-lam d2_k); factoring out exp(-lam d2_min) must be added back."""
    from fescape.cv import CollectiveVariable, CVSet
    from fescape.fes import path_cv
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="a")])
    images = np.linspace(0.0, 2.0, 5).reshape(-1, 1)
    z = np.array([[7.0]])                       # far from every image -> large offset
    lam = 2.0
    _, zeta = path_cv(z, images, lam, cvset)
    d2 = np.sum(cvset.diff(z[:, None, :], images) ** 2, axis=-1)
    expected = -(1.0 / lam) * np.log(np.sum(np.exp(-lam * d2), axis=-1))
    np.testing.assert_allclose(zeta, expected, rtol=1e-9)


def _toy_umbrella_setup(M=6):
    from fescape.cv import CollectiveVariable, CVSet
    from fescape.engines.mock import MockEngine
    from fescape.string import String
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    string = String(np.linspace(-1.0, 1.0, M).reshape(-1, 1))
    engine = MockEngine(cvset, z0=np.array([-1.0]))
    return cvset, string, engine


def test_run_umbrella_subset_and_collect(tmp_path):
    """One process per window (a scheduler array job) must reproduce the serial loop: each window writes
    its own file, and collect refuses to proceed while any window is missing."""
    from fescape.fes import run_umbrella, collect_window_samples
    M = 6
    wdir = tmp_path / "windows"
    kw = {"window_steps": 40, "window_equil_steps": 5, "record_stride": 0}
    for w in range(M):
        cvset, string, engine = _toy_umbrella_setup(M)
        out = run_umbrella(engine, cvset, string, 10.0, fes_kw=kw, logger=lambda *_: None,
                           windows=[w], window_dir=str(wdir))
        assert sum(x is not None for x in out) == 1 and out[w] is not None
        if w < M - 1:                      # incomplete set must be refused, not silently truncated
            with pytest.raises(FileNotFoundError, match="have no samples"):
                collect_window_samples(str(wdir), M)
    got = collect_window_samples(str(wdir), M)
    assert len(got) == M and all(len(g) > 0 for g in got)


def test_run_umbrella_rejects_out_of_range_window(tmp_path):
    from fescape.fes import run_umbrella
    cvset, string, engine = _toy_umbrella_setup(4)
    with pytest.raises(ValueError, match="out of range"):
        run_umbrella(engine, cvset, string, 10.0, fes_kw={"window_steps": 10},
                     logger=lambda *_: None, windows=[9])


def test_window_steps_never_overruns_and_honours_per_window_override():
    """The old loop ran a whole stride past the target whenever window_steps was not a stride multiple,
    and every window was forced to the same length — which is what blocks spending more samples on a
    barrier region than on a flat basin."""
    from fescape.fes import run_umbrella, window_steps_for
    from fescape.engine_defaults import FES_KW, merged
    cfg = merged(FES_KW, {"window_steps": 100, "window_steps_by_index": {2: 250}})
    assert window_steps_for(cfg, 0) == 100 and window_steps_for(cfg, 2) == 250

    cvset, string, engine = _toy_umbrella_setup(4)
    ran = []
    real_run = engine.run
    def counting_run(steps):
        ran.append(steps); return real_run(steps)
    engine.run = counting_run
    run_umbrella(engine, cvset, string, 10.0, logger=lambda *_: None, windows=[0],
                 fes_kw={"window_steps": 105, "window_equil_steps": 0, "record_stride": 0})
    assert sum(ran) == 105, f"ran {sum(ran)} steps for a 105-step window"


def test_window_force_resolution_is_explicit_about_cv_and_window_axes():
    cfg = {"window_force": [2.0, 3.0], "window_force_by_index": {1: 5.0, "2": [7.0, 11.0]}}
    np.testing.assert_array_equal(fes.window_force_table(cfg, 3, 2), [[2, 3], [5, 5], [7, 11]])
    # Even when n_windows == nCV, the global 1D array always describes the CV axis.
    np.testing.assert_array_equal(fes.window_force_table({"window_force": [2, 3]}, 2, 2),
                                  [[2, 3], [2, 3]])
    with pytest.raises(ValueError, match="out of range"):
        fes.window_force_table(cfg, 2, 2)
    with pytest.raises(ValueError, match="per-CV vector"):
        fes.window_force_table({"window_force": [2, 3, 4]}, 3, 2)


@pytest.mark.parametrize("bad_force", [0, -1, np.nan, np.inf, [], [[1, 2], [3, 4]], [1, -1]])
def test_window_force_rejects_invalid_or_ambiguous_values(bad_force):
    with pytest.raises(ValueError, match="force"):
        fes.window_force_for({"window_force": 2, "window_force_by_index": {0: bad_force}}, 0, 2)


def test_mbar_cross_window_energies_match_analytic_harmonic_and_cosine_biases(monkeypatch):
    import pymbar
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)]),
                   CollectiveVariable("torsion", [(0, 1, 2, 3)])])
    centers = np.array([[1.0, np.deg2rad(179)], [2.0, np.deg2rad(-179)]])
    samples = [np.array([[1.2, np.deg2rad(-178)], [0.9, np.deg2rad(177)]]),
               np.array([[2.1, np.deg2rad(178)], [1.8, np.deg2rad(-177)]])]
    captured = {}

    class CapturedInput(Exception):
        pass

    def capture(u_kn, N_k, **kwargs):
        captured.update(u_kn=u_kn.copy(), N_k=N_k.copy())
        raise CapturedInput

    monkeypatch.setattr(pymbar, "FES", capture)
    with pytest.raises(CapturedInput):
        fes.fes_mbar(samples, centers, [2.0, 3.0], cvset,
                      fes_kw={"temperature_K": KT1_TEMP, "decorrelate": False,
                              "window_force_by_index": {1: [5.0, 7.0]}})
    z = np.concatenate(samples)
    expected = np.array([0.5 * a * (z[:, 0] - center[0]) ** 2
                         + b * (1 - np.cos(z[:, 1] - center[1]))
                         for center, (a, b) in zip(centers, [[2, 3], [5, 7]])])
    np.testing.assert_allclose(captured["u_kn"], expected, atol=1e-12)
    np.testing.assert_array_equal(captured["N_k"], [2, 2])


def test_decorrelation_observable_uses_each_windows_force_vector():
    from types import SimpleNamespace
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)]),
                   CollectiveVariable("distance", [(2, 3)])])
    samples = [np.array([[1, 0], [2, 1], [3, 2], [4, 3]], dtype=float)] * 2
    centers = np.zeros((2, 2))
    forces = np.array([[2, 3], [5, 7]], dtype=float)
    observed = []

    def detect(values, **kwargs):
        observed.append(values.copy())
        return 0, 1.0, len(values)

    timeseries = SimpleNamespace(detect_equilibration=detect,
                                 subsample_correlated_data=lambda values, **kwargs: np.arange(len(values)))
    clean, _ = fes._decorrelate_umbrella_samples(samples, centers, forces, cvset,
                                                {"decorrelate": True}, timeseries)
    for i in range(2):
        np.testing.assert_array_equal(clean[i], samples[i])
        np.testing.assert_allclose(observed[i], np.sum(0.5 * forces[i] * samples[i] ** 2, axis=1))


def test_atomic_npz_failure_keeps_prior_target_and_cleans_temp(monkeypatch, tmp_path):
    from fescape.fes import atomic_save_npz

    target = tmp_path / "result.npz"
    target.write_bytes(b"previous")

    def fail_after_partial(path, **arrays):
        path.write_bytes(b"partial")
        raise OSError("simulated write failure")

    monkeypatch.setattr(np, "savez", fail_after_partial)
    with pytest.raises(OSError, match="simulated"):
        atomic_save_npz(target, value=np.arange(3))

    assert target.read_bytes() == b"previous"
    assert list(tmp_path.glob(".*.tmp.npz")) == []


def _acceptance_fixture():
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    string = String(np.linspace(-1.0, 1.0, 5).reshape(-1, 1))
    result = {
        "s": np.linspace(0.0, 1.0, 9),
        "F_s": np.array([0.0, 0.5, 1.5, 3.0, 4.0, 3.0, 1.5, 0.5, 0.0]),
        "adjacent_overlap": np.full(4, 0.10),
        "n_samples_uncorrelated": np.full(5, 100),
    }
    cfg = {"min_effective_samples": 50, "min_neighbor_overlap": 0.03,
           "require_internal_maximum": True}
    return cvset, string, result, cfg


def test_fes_acceptance_passes_connected_internal_barrier():
    from fescape.fe_core import _validate_fes_acceptance
    cvset, string, result, cfg = _acceptance_fixture()
    _validate_fes_acceptance(result, string, cvset, cfg, segment_bounds=[5], label="test")


@pytest.mark.parametrize("defect, match", [
    ("overlap", "neighbor overlap"),
    ("effective", "effective samples"),
    ("gap", "internal PMF bins"),
    ("endpoint", "has not turned over"),
])
def test_fes_acceptance_rejects_scientific_support_defects(defect, match):
    from fescape.fe_core import _validate_fes_acceptance
    cvset, string, result, cfg = _acceptance_fixture()
    if defect == "overlap":
        result["adjacent_overlap"][2] = 0.001
    elif defect == "effective":
        result["n_samples_uncorrelated"][1] = 12
    elif defect == "gap":
        result["F_s"][4] = np.nan
    else:
        result["F_s"] = np.linspace(0.0, 4.0, 9)
    with pytest.raises(RuntimeError, match=match):
        _validate_fes_acceptance(
            result, string, cvset, cfg, segment_bounds=[5], label="test")


@pytest.mark.parametrize("missing, match", [
    ("n_samples_uncorrelated", "effective-sample diagnostics"),
    ("adjacent_overlap", "neighbor-overlap diagnostics"),
])
def test_fes_acceptance_fails_closed_when_diagnostics_are_missing(missing, match):
    from fescape.fe_core import _validate_fes_acceptance
    cvset, string, result, cfg = _acceptance_fixture()
    result.pop(missing)
    with pytest.raises(RuntimeError, match=match):
        _validate_fes_acceptance(
            result, string, cvset, cfg, segment_bounds=[5], label="test")


def test_fes_acceptance_rejects_endpoint_tied_maximum():
    from fescape.fe_core import _validate_fes_acceptance
    cvset, string, result, cfg = _acceptance_fixture()
    result["F_s"] = np.array([0.0, 0.5, 1.5, 3.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    with pytest.raises(RuntimeError, match="has not turned over"):
        _validate_fes_acceptance(
            result, string, cvset, cfg, segment_bounds=[5], label="test")


def test_finalize_rejects_before_writing_fes_artifacts(monkeypatch, tmp_path):
    from fescape.fe_core import finalize_fes
    cvset, string, result, acceptance = _acceptance_fixture()
    result["adjacent_overlap"][1] = 0.0
    monkeypatch.setattr("fescape.fes.fes_mbar", lambda *args, **kwargs: result)
    cfg = {"fes": {"window_force": 20.0, "estimator": "mbar", **acceptance},
           "topology": "unused.parm7"}
    # A rejected rerun must invalidate prior publications, not merely avoid writing replacements.
    for name in ("fes.npz", "string_final.npy", "pmf.png", "fes_2d.png", "ts.rst7", "ts_meta.json"):
        (tmp_path / name).write_text("stale")

    with pytest.raises(RuntimeError, match="MBAR acceptance failed"):
        finalize_fes(
            cfg, tmp_path, cvset, string,
            samples=[np.zeros((10, 1)) for _ in range(5)], rec_summary=None,
            segment_bounds=[5], logger=lambda *_: None)

    assert not (tmp_path / "fes.npz").exists()
    assert not (tmp_path / "string_final.npy").exists()
    assert not (tmp_path / "pmf.png").exists()
    assert not (tmp_path / "fes_2d.png").exists()
    assert not (tmp_path / "ts.rst7").exists()
    assert not (tmp_path / "ts_meta.json").exists()
