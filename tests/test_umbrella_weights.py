"""Configurational MBAR weights for recorded umbrella frames and their exact row provenance."""
import numpy as np
import pytest

from fescape import fes
from fescape.cv import CollectiveVariable, CVSet

pytest.importorskip("pymbar")

KT1_TEMP = 1.0 / fes.KB_KCAL


def _distance_cv():
    return CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])


def test_reweight_recovers_analytic_harmonic_equilibrium_with_unequal_windows():
    """Remove an asymmetric mixture of umbrellas from a known physical harmonic potential."""
    rng = np.random.default_rng(129)
    physical_mean, physical_force = -0.25, 1.5
    centers = np.array([-1.5, -0.5, 0.5, 1.5, 2.5])[:, None]
    forces = np.array([2.0, 3.0, 4.0, 3.0, 2.0])
    counts = [800, 1100, 1600, 2300, 3200]
    # Under U(x) + B_i(x), the exact distribution is Gaussian with these moments (kT=1).
    samples = [rng.normal((physical_force * physical_mean + force * center[0])
                          / (physical_force + force),
                          np.sqrt(1.0 / (physical_force + force)), (n, 1))
               for center, force, n in zip(centers, forces, counts)]
    result = fes.reweight_umbrella_samples(
        samples, centers, forces[0], _distance_cv(),
        fes_kw={"temperature_K": KT1_TEMP, "decorrelate": False,
                "window_force_by_index": dict(enumerate(forces))})
    x, weights = result["cv"][:, 0], result["weights"]
    assert abs(np.mean(x) - physical_mean) > 0.4  # The raw window mixture is strongly biased.
    assert np.dot(weights, x) == pytest.approx(physical_mean, abs=0.08)
    assert np.dot(weights, (x - physical_mean) ** 2) == pytest.approx(
        1.0 / physical_force, abs=0.10)
    assert weights.sum() == pytest.approx(1.0)
    assert result["target_effective_samples"] == pytest.approx(1.0 / np.dot(weights, weights))
    np.testing.assert_array_equal(result["N_k"], counts)
    np.testing.assert_array_equal(result["window_force_constants"][:, 0], forces)
    assert result["overlap_matrix"].shape == (5, 5)
    assert result["adjacent_overlap"].shape == (4,)
    np.testing.assert_allclose(result["overlap_matrix"].sum(axis=1), 1.0, atol=1e-6)


def test_reweight_cosine_torsion_recovers_uniform_circle_across_branch_cut():
    """Von Mises umbrellas on a free rotor must recover uniform angular moments."""
    rng = np.random.default_rng(1984)
    cvset = CVSet([CollectiveVariable("torsion", [(0, 1, 2, 3)], name="phi")])
    centers = np.array([-3.0, -1.0, 1.0, 3.0])[:, None]
    forces = [1.0, 2.0, 3.0, 1.5]
    counts = [700, 900, 1600, 3200]
    samples = [rng.vonmises(center[0], force, n)[:, None]
               for center, force, n in zip(centers, forces, counts)]
    result = fes.reweight_umbrella_samples(
        samples, centers, 1.0, cvset,
        fes_kw={"temperature_K": KT1_TEMP, "decorrelate": False,
                "window_force_by_index": dict(enumerate(forces))})
    phi, weights = result["cv"][:, 0], result["weights"]
    assert abs(np.mean(np.cos(phi))) > 0.1
    assert np.dot(weights, np.cos(phi)) == pytest.approx(0.0, abs=0.08)
    assert np.dot(weights, np.sin(phi)) == pytest.approx(0.0, abs=0.08)
    assert np.dot(weights, np.cos(phi) ** 2) == pytest.approx(0.5, abs=0.05)


def test_reweight_maps_retained_rows_back_after_equilibration_and_subsampling(monkeypatch):
    from pymbar import timeseries

    # These are coordinate-record CV rows. Their indices need not coincide with an independently
    # sampled PMF CV stream, whose sample_stride may be different from record_stride.
    samples = [np.arange(7)[:, None] / 10.0, 0.4 + np.arange(9)[:, None] / 10.0]
    centers = np.array([[0.0], [0.5]])
    t0s = iter([2, 1])
    monkeypatch.setattr(timeseries, "detect_equilibration",
                        lambda values, **kwargs: (next(t0s), 2.0, 3.0))
    monkeypatch.setattr(timeseries, "subsample_correlated_data",
                        lambda values, **kwargs: np.arange(0, len(values), 2))
    result = fes.reweight_umbrella_samples(
        samples, centers, 1.0, _distance_cv(), fes_kw={"temperature_K": KT1_TEMP})
    np.testing.assert_array_equal(result["sample_indices"], [2, 4, 6, 1, 3, 5, 7])
    np.testing.assert_array_equal(result["sample_windows"], [0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(result["timeseries_t0"], [2, 1])
    np.testing.assert_array_equal(result["n_samples_raw"], [7, 9])
    np.testing.assert_array_equal(result["N_k"], [3, 4])
    expected = np.asarray([samples[w][i]
                           for w, i in zip(result["sample_windows"], result["sample_indices"])])
    np.testing.assert_array_equal(result["cv"], expected)
    assert result["weights"].shape == (len(expected),)


def test_single_window_weights_equal_exact_unbiasing_factor():
    """For a single source ensemble, relative target weights are exactly exp(+beta B)."""
    samples = [np.array([[-0.3], [0.1], [0.4], [0.7]])]
    result = fes.reweight_umbrella_samples(
        samples, np.array([[0.2]]), 2.0, _distance_cv(),
        fes_kw={"temperature_K": KT1_TEMP, "decorrelate": False})
    expected = np.exp((samples[0][:, 0] - 0.2) ** 2)
    np.testing.assert_allclose(result["weights"], expected / expected.sum(), rtol=1e-6)
    np.testing.assert_array_equal(result["sample_indices"], np.arange(4))
    assert result["overlap_matrix"].shape == (1, 1)
    assert result["adjacent_overlap"].shape == (0,)


@pytest.mark.parametrize("temperature", [None, 0, -100, np.nan, np.inf, [300.0]])
def test_reweight_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature_K"):
        fes.reweight_umbrella_samples([np.zeros((3, 1))], np.zeros((1, 1)), 1.0,
                                      _distance_cv(), fes_kw={"temperature_K": temperature})


def test_reweight_requires_explicit_temperature_and_bias():
    with pytest.raises(ValueError, match="recorded temperature_K"):
        fes.reweight_umbrella_samples([np.zeros((3, 1))], np.zeros((1, 1)), 1.0,
                                      _distance_cv())
    with pytest.raises(ValueError, match="recorded umbrella force"):
        fes.reweight_umbrella_samples([np.zeros((3, 1))], np.zeros((1, 1)), None,
                                      _distance_cv(), fes_kw={"temperature_K": KT1_TEMP})


@pytest.mark.parametrize("missing", [None, np.empty((0, 1)), np.ones((3, 2))])
def test_reweight_rejects_missing_or_malformed_window(missing):
    with pytest.raises(ValueError, match="window 1 samples must have shape"):
        fes.reweight_umbrella_samples([np.zeros((3, 1)), missing], np.zeros((2, 1)), 1.0,
                                      _distance_cv(), fes_kw={"temperature_K": KT1_TEMP})


def test_reweight_rejects_nonfinite_samples_and_centers():
    kwargs = {"fes_kw": {"temperature_K": KT1_TEMP}}
    with pytest.raises(RuntimeError, match="non-finite CV samples"):
        fes.reweight_umbrella_samples([np.array([[0.0], [np.nan]])], np.zeros((1, 1)),
                                      1.0, _distance_cv(), **kwargs)
    with pytest.raises(ValueError, match="centers must be finite"):
        fes.reweight_umbrella_samples([np.zeros((3, 1))], np.array([[np.inf]]),
                                      1.0, _distance_cv(), **kwargs)


def test_reweight_rejects_incomplete_window_center_mapping():
    with pytest.raises(ValueError, match="centers must have shape"):
        fes.reweight_umbrella_samples([np.zeros((3, 1))], np.zeros((2, 1)), 1.0,
                                      _distance_cv(), fes_kw={"temperature_K": KT1_TEMP})
