"""Committor ensembles: finite-shot uncertainty, configurational weights, and resumable shooting."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.stats import binomtest

from fescout import committor


def _point(n_P, n_shots, *, weight=1.0, n_uncommitted=0):
    committed = n_shots - n_uncommitted
    interval = (binomtest(n_P, committed).proportion_ci(method="wilson")
                if committed else (np.nan, np.nan))
    return {"n_P": int(n_P), "n_R": int(committed - n_P), "n_shots": int(n_shots),
            "n_uncommitted": int(n_uncommitted), "n_start_in_basin": 0,
            "pB": n_P / committed if committed else np.nan,
            "pB_ci95": list(interval), "weight": weight}


def test_equal_committors_have_shot_broadening_but_negligible_intrinsic_spread():
    """Independent binomial draws at true q=1/2 produce variance 1/(4 n), not a broad TSE."""
    rng = np.random.default_rng(246)
    n_shots, n_structures = 20, 2500
    points = [_point(k, n_shots) for k in rng.binomial(n_shots, 0.5, n_structures)]
    result = committor.summarize_ensemble(points, seed=811, n_bootstrap=100)
    assert result["status"] == "distribution_estimated"
    assert result["mean"] == pytest.approx(0.5, abs=0.01)
    assert result["observed_std"] == pytest.approx(np.sqrt(0.25 / n_shots), abs=0.01)
    assert abs(result["intrinsic_variance"]) < 0.002
    assert result["intrinsic_std"] < 0.045
    assert result["effective_structures"] == pytest.approx(n_structures)
    assert result["dynamical_tse_validated"] is False


def test_noise_corrected_variance_recovers_known_heterogeneous_population():
    """A mixture of q=0.2 and q=0.8 has intrinsic variance 0.09 despite noisy shot estimates."""
    rng = np.random.default_rng(309)
    true_q = np.repeat([0.2, 0.8], 1000)
    n_shots = 10
    points = [_point(k, n_shots) for k in rng.binomial(n_shots, true_q)]
    result = committor.summarize_ensemble(points, n_bootstrap=100)
    assert result["mean"] == pytest.approx(0.5, abs=0.015)
    assert result["intrinsic_variance"] == pytest.approx(0.09, abs=0.006)
    assert result["observed_std"] > result["intrinsic_std"]
    assert result["dynamical_tse_validated"] is False


def test_zero_one_mixture_with_mean_half_remains_heterogeneous_and_unvalidated():
    points = [_point(0, 40), _point(40, 40)]
    ensemble = committor.summarize_ensemble(points, n_bootstrap=100)
    assessment = committor.assess_committor_points(points)
    assert ensemble["mean"] == 0.5
    assert ensemble["observed_std"] == 0.5
    assert ensemble["intrinsic_variance"] == 0.25  # No binomial broadening at q=0 or 1.
    assert ensemble["intrinsic_std"] == 0.5
    assert assessment["status"] == "heterogeneous_committors"
    assert ensemble["dynamical_tse_validated"] is False
    assert assessment["dynamical_tse_validated"] is False


def test_configuration_importance_weights_do_not_pool_unequal_shot_counts():
    points = [_point(2, 10, weight=3.0), _point(80, 100, weight=1.0)]
    result = committor.summarize_ensemble(points, seed=301, n_bootstrap=100)
    # The configurational target weights are 3:1, independently of allocating 10 versus 100 shots.
    assert result["mean"] == pytest.approx(0.35)
    assert result["mean"] != pytest.approx((2 + 80) / (10 + 100))
    assert result["mean"] != pytest.approx((0.2 + 0.8) / 2)
    assert result["configuration_weights"] == [0.75, 0.25]
    assert result["effective_structures"] == pytest.approx(1.6)
    assert result["observed_std"] ** 2 == pytest.approx(0.0675)
    assert sum(result["histogram_probability"]) == pytest.approx(1.0)
    assert result["histogram_probability"][2] == pytest.approx(0.75)
    assert result["histogram_probability"][8] == pytest.approx(0.25)


def test_distribution_summary_agrees_with_weighted_ensemble_when_all_shots_commit():
    points = [_point(2, 10, weight=3.0), _point(80, 100, weight=1.0)]
    result = committor.committor_distribution(
        None, None, [np.zeros((1, 3)), np.ones((1, 3))], {}, {}, 100, 20, 5,
        completed_points=points, logger=lambda *_: None)
    assert result["pB_mean"] == pytest.approx(0.35)
    assert result["pB_mean"] == pytest.approx(result["ensemble"]["mean"])
    assert result["pB_std"] == pytest.approx(result["ensemble"]["observed_std"])
    assert "configuration-weighted" in result["mean_scope"]
    assert "conditional on observed commitment" in result["mean_scope"]


def test_importance_weighted_noise_correction_with_unequal_shot_counts():
    """Known population: weights 1:3 on q=0.3:0.7 give mean .6 and variance .03."""
    rng = np.random.default_rng(728)
    true_q = np.repeat([0.3, 0.7], 1000)
    n_shots = np.repeat([8, 40], 1000)
    weights = np.repeat([1.0, 3.0], 1000)
    points = [_point(k, n, weight=w)
              for k, n, w in zip(rng.binomial(n_shots, true_q), n_shots, weights)]
    result = committor.summarize_ensemble(points, n_bootstrap=100)
    assert result["mean"] == pytest.approx(0.6, abs=0.01)
    assert result["intrinsic_variance"] == pytest.approx(0.03, abs=0.004)
    assert result["effective_structures"] == pytest.approx(1600.0)


def test_any_censoring_suppresses_intrinsic_inference_and_retains_weighted_bounds():
    # Both committed-only estimates are 1/2, but 80% of the first structure's shots are unresolved.
    points = [_point(1, 10, weight=3.0, n_uncommitted=8), _point(5, 10, weight=1.0)]
    result = committor.summarize_ensemble(points)
    assert result["status"] == "censored_inconclusive"
    np.testing.assert_allclose(result["weighted_censoring_bounds"], [0.2, 0.8])
    assert result["max_censored_fraction"] == 0.8
    for key in ("mean", "mean_ci95", "intrinsic_variance", "intrinsic_std",
                "intrinsic_variance_ci95", "histogram_probability"):
        assert key not in result
    assert result["dynamical_tse_validated"] is False


def test_bootstrap_reproducible_and_invariant_to_common_weight_scale():
    points = [_point(k, 20, weight=w) for k, w in zip([3, 7, 11, 13, 17], [1., 3., 2., 5., 1.])]
    first = committor.summarize_ensemble(points, seed=431, n_bootstrap=200)
    repeat = committor.summarize_ensemble(deepcopy(points), seed=431, n_bootstrap=200)
    assert first == repeat
    scaled = [dict(point, weight=100 * point["weight"]) for point in points]
    other = committor.summarize_ensemble(scaled, seed=431, n_bootstrap=200)
    for key in ("mean", "mean_ci95", "observed_std", "intrinsic_variance", "intrinsic_variance_ci95",
                "configuration_weights", "effective_structures", "histogram_probability"):
        np.testing.assert_allclose(first[key], other[key], atol=1e-12)


@pytest.mark.parametrize("weight", [0.0, -1.0, np.nan, np.inf])
def test_invalid_configuration_weight_is_rejected(weight):
    with pytest.raises(ValueError, match="weights must be finite and positive"):
        committor.summarize_ensemble([_point(2, 4, weight=weight), _point(2, 4)])


def test_intrinsic_inference_requires_multiple_structures_and_repeated_shots():
    assert committor.summarize_ensemble([])["status"] == "insufficient_structures"
    for points in ([_point(10, 20)], [_point(0, 1), _point(1, 1)]):
        result = committor.summarize_ensemble(points)
        assert result["status"] == "insufficient_structures_or_shots"
        assert "intrinsic_variance" not in result


def test_resume_reuses_completed_configurations_and_checkpoint_callbacks(monkeypatch):
    calls = []

    def shoot(engine, cvset, positions, basin_R, basin_P, n_shots, max_steps, check_every,
              *, base_seed, logger, box_ang):
        index = int(positions[0, 0])
        calls.append((index, base_seed, np.array(box_ang).copy()))
        return {**_point([2, 5, 8][index], n_shots), "base_seed": base_seed,
                "box_ang": np.asarray(box_ang).tolist()}

    monkeypatch.setattr(committor, "shoot_committor", shoot)
    points = [{"positions_ang": np.full((2, 3), i), "box_ang": np.diag([10. + i] * 3),
               "frame": 11 + i, "weight": [1., 2., 4.][i]} for i in range(3)]
    kwargs = dict(engine=None, cvset=None, points=points, basin_R={}, basin_P={},
                  n_shots=10, max_steps=20, check_every=5, base_seed=321, logger=lambda *_: None)
    baseline = committor.committor_distribution(**kwargs)
    baseline_calls = deepcopy(calls)
    calls.clear()
    checkpoints = []

    class Interrupted(Exception):
        pass

    def stop_after_first(partial):
        checkpoints.append(deepcopy(partial))
        raise Interrupted

    with pytest.raises(Interrupted):
        committor.committor_distribution(**kwargs, on_point=stop_after_first)
    saved = deepcopy(checkpoints[0])
    resumed_callbacks = []
    resumed = committor.committor_distribution(
        **kwargs, completed_points=saved,
        on_point=lambda partial: resumed_callbacks.append(deepcopy(partial)))
    assert [call[0] for call in calls] == [0, 1, 2]  # Interrupted point 0 was not shot again.
    assert [call[1] for call in calls] == [call[1] for call in baseline_calls]
    for actual, expected in zip(calls, baseline_calls):
        np.testing.assert_array_equal(actual[2], expected[2])
    assert [len(partial) for partial in resumed_callbacks] == [2, 3]
    assert len(saved) == 1  # The caller's checkpoint list itself was not appended to.
    assert resumed["per_point"] == baseline["per_point"]
    assert resumed["ensemble"] == baseline["ensemble"]
    assert [p["point_index"] for p in resumed["per_point"]] == [0, 1, 2]
    assert [p["frame"] for p in resumed["per_point"]] == [11, 12, 13]
    before = len(calls)
    completed = committor.committor_distribution(**kwargs, completed_points=resumed["per_point"])
    assert len(calls) == before
    assert completed["ensemble"] == resumed["ensemble"]


def test_resume_rejects_more_results_than_selected_configurations():
    with pytest.raises(ValueError, match="more completed shooting points"):
        committor.committor_distribution(
            None, None, [], {}, {}, 10, 20, 5, logger=lambda *_: None,
            completed_points=[_point(5, 10)])
