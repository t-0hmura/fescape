"""Chronological PMF blocks preserve sampling semantics and expose unsupported estimates."""
import numpy as np
import pytest

from fescout import fes
from fescout.cv import CollectiveVariable, CVSet


def _inputs(n_blocks=3, n_bins=5, lengths=(9, 11)):
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="r"),
                   CollectiveVariable("torsion", [(0, 1, 2, 3)], name="phi")])
    centers = np.array([[1.0, np.deg2rad(179)], [2.0, np.deg2rad(-179)]])
    samples = [np.column_stack([np.arange(n) + 100 * i, np.linspace(-3.1, 3.1, n)])
               for i, n in enumerate(lengths)]
    cfg = {"convergence_blocks": n_blocks, "n_bins_s": n_bins,
           "temperature_K": 310.0, "decorrelate": True, "min_effective_samples": 1,
           "min_neighbor_overlap": 0.03, "require_internal_maximum": True,
           "window_force_by_index": {1: [4.0, 5.0]}, "pcv_lambda": 0.7}
    return samples, centers, [2.0, 3.0], cvset, cfg


def _estimate(curve, block, *, overlap=0.10):
    edges = np.linspace(0.0, 1.0, len(curve) + 1)
    return {"F_s": np.asarray(curve, float), "s": 0.5 * (edges[:-1] + edges[1:]),
            "n_samples_uncorrelated": np.array([len(sample) for sample in block]),
            "adjacent_overlap": np.array([overlap])}


def test_blocks_partition_each_window_chronologically_without_changing_sampling_parameters(monkeypatch):
    samples, centers, k, cvset, cfg = _inputs()
    original = [sample.copy() for sample in samples]
    calls = []

    def estimator(block, actual_centers, actual_k, actual_cvset, fes_kw=None, lam=None):
        b = len(calls)
        calls.append([row.copy() for row in block])
        np.testing.assert_array_equal(actual_centers, centers)
        assert actual_cvset is cvset
        assert actual_k == k
        assert fes_kw == {**cfg, **{key: value for key, value in fes.FES_KW.items() if key not in cfg},
                          "convergence_blocks": 0}
        assert lam == 1.3  # The caller's primary-PMF lambda overrides the config value for every block.
        # The product basin is lower than the reactant basin: forward barrier != whole PMF range.
        return _estimate(np.array([5., 7., 10. + b, 6., 3.]) + b * 20, block)

    monkeypatch.setattr(fes, "fes_mbar", estimator)
    result = fes.analyze_fes_blocks(samples, centers, k, cvset, cfg, lam=1.3)
    expected_counts = np.array([[3, 4], [3, 4], [3, 3]])
    np.testing.assert_array_equal(result["block_n_samples"], expected_counts)
    np.testing.assert_array_equal(result["block_start_indices"], [[0, 0], [3, 4], [6, 8]])
    np.testing.assert_array_equal(result["block_stop_indices"], [[3, 4], [6, 8], [9, 11]])
    for w in range(2):
        np.testing.assert_array_equal(np.concatenate([block[w] for block in calls]), original[w])
        np.testing.assert_array_equal(samples[w], original[w])
    np.testing.assert_array_equal(result["block_valid"], [True, True, True])
    np.testing.assert_allclose(result["block_barriers"], [5., 6., 7.])
    np.testing.assert_allclose(result["block_raw_barriers"], [5., 6., 7.])
    np.testing.assert_allclose(result["block_reference_offsets"], [5., 25., 45.])
    np.testing.assert_allclose(result["block_F_s"][:, 0], 0.0)
    assert result["block_reference_index"] == 0
    assert result["block_reference_available"] is True
    assert cfg["convergence_blocks"] == 3
    assert "converged" not in result


def test_curves_align_at_first_bin_populated_in_every_block(monkeypatch):
    inputs = _inputs()
    curves = [np.array([np.nan, 2., 5., 1., np.nan]),
              np.array([0., 3., 6., 2., np.nan]), np.array([np.nan, 4., 7., 3., 0.])]
    pending = iter(curves)
    monkeypatch.setattr(fes, "fes_mbar", lambda block, *args, **kwargs: _estimate(next(pending), block))
    result = fes.analyze_fes_blocks(*inputs)
    assert result["block_reference_available"] is True
    assert result["block_reference_index"] == 1
    assert result["block_reference_s"] == pytest.approx(0.3)
    np.testing.assert_allclose(result["block_reference_offsets"], [2., 3., 4.])
    np.testing.assert_allclose(result["block_F_s"], np.asarray(curves) - np.array([2., 3., 4.])[:, None],
                               equal_nan=True)
    assert np.all(result["block_valid"])


def test_no_common_reference_is_explicit_and_preserves_individual_estimator_offsets(monkeypatch):
    inputs = _inputs(n_blocks=2, n_bins=7)
    curves = [np.array([2., 5., 1., np.nan, np.nan, np.nan, np.nan]),
              np.array([np.nan, np.nan, np.nan, np.nan, 9., 12., 8.])]
    pending = iter(curves)
    monkeypatch.setattr(fes, "fes_mbar", lambda block, *args, **kwargs: _estimate(next(pending), block))
    result = fes.analyze_fes_blocks(*inputs)
    assert result["block_reference_available"] is False
    assert result["block_reference_index"] == -1
    assert np.isnan(result["block_reference_s"])
    assert np.isnan(result["block_reference_offsets"]).all()
    np.testing.assert_allclose(result["block_F_s"], curves, equal_nan=True)
    np.testing.assert_allclose(result["block_barriers"], [3., 3.])


def test_failed_estimates_and_failed_support_remain_visible_in_their_original_blocks(monkeypatch,
                                                                                     tmp_path):
    samples, centers, k, cvset, cfg = _inputs(n_blocks=4, lengths=(12, 12))
    calls = []

    def estimator(block, *args, **kwargs):
        b = len(calls)
        calls.append(b)
        if b == 1:
            raise RuntimeError("fixture MBAR solve failed")
        if b == 2:
            return _estimate([0., 2., np.nan, 3., 0.], block)
        return _estimate([0., 2., 5., 1., -2.], block, overlap=0.001 if b == 3 else 0.1)

    monkeypatch.setattr(fes, "fes_mbar", estimator)
    result = fes.analyze_fes_blocks(samples, centers, k, cvset, cfg)
    assert calls == [0, 1, 2, 3]
    np.testing.assert_array_equal(result["block_valid"], [True, False, False, False])
    np.testing.assert_allclose(result["block_barriers"], [5., np.nan, np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(result["block_raw_barriers"], [5., np.nan, 3., 5.], equal_nan=True)
    assert np.isnan(result["block_F_s"][1]).all()
    assert np.isfinite(result["block_F_s"][[0, 2, 3]]).any()
    assert "fixture MBAR solve failed" in result["block_failure_messages"][1]
    assert "internal PMF bins" in result["block_failure_messages"][2]
    assert "neighbor overlap" in result["block_failure_messages"][3]
    assert result["block_reference_available"] is False
    # Failure messages must persist alongside numeric arrays through the actual FES artifact writer.
    from fescout.analysis import save_results
    save_results(tmp_path, centers, result)
    with np.load(tmp_path / "fes.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["block_valid"], result["block_valid"])
        np.testing.assert_array_equal(saved["block_failure_messages"], result["block_failure_messages"])


def test_shorter_blocks_do_not_lower_effective_sample_acceptance_threshold(monkeypatch):
    samples, centers, k, cvset, cfg = _inputs(n_blocks=4, lengths=(8, 8))
    cfg["min_effective_samples"] = 3  # The full data exceed 3/window; each two-row block does not.
    monkeypatch.setattr(fes, "fes_mbar",
                        lambda block, *args, **kwargs: _estimate([0., 2., 5., 1., -2.], block))
    result = fes.analyze_fes_blocks(samples, centers, k, cvset, cfg)
    assert not result["block_valid"].any()
    assert np.isnan(result["block_barriers"]).all()
    np.testing.assert_allclose(result["block_raw_barriers"], 5.0)
    assert all("effective samples below 3" in message for message in result["block_failure_messages"])


def test_declared_multistep_segments_are_passed_to_every_block_acceptance_check(monkeypatch):
    from fescout import fe_core

    samples, centers, k, cvset, cfg = _inputs(n_blocks=2, n_bins=9)
    samples.append(samples[0].copy())
    centers = np.vstack([centers, [3.0, np.deg2rad(-178)]])
    segment_bounds = [2, 3]  # Two steps share the middle of three images.
    seen = []
    validate = fe_core._validate_fes_acceptance

    def acceptance(estimate, string, actual_cvset, actual_cfg, segment_bounds=None, **kwargs):
        seen.append(list(segment_bounds))
        return validate(estimate, string, actual_cvset, actual_cfg,
                        segment_bounds=segment_bounds, **kwargs)

    def estimator(block, *args, **kwargs):
        result = _estimate([0., 3., 5., 2., 1., 4., 6., 2., 0.], block)
        result["adjacent_overlap"] = np.full(2, 0.1)
        return result

    monkeypatch.setattr(fe_core, "_validate_fes_acceptance", acceptance)
    monkeypatch.setattr(fes, "fes_mbar", estimator)
    result = fes.analyze_fes_blocks(samples, centers, k, cvset, cfg,
                                    segment_bounds=segment_bounds)
    assert seen == [[2, 3], [2, 3]]
    assert np.all(result["block_valid"])
    assert segment_bounds == [2, 3]


@pytest.mark.parametrize("defect", ["wrong_grid", "nonfinite", "endpoint", "missing_counts",
                                    "missing_overlap"])
def test_incomplete_or_inconsistent_estimates_cannot_pass_block_support(monkeypatch, defect):
    inputs = _inputs(n_blocks=2)

    def estimator(block, *args, **kwargs):
        result = _estimate([0., 2., 5., 1., -2.], block)
        if defect == "wrong_grid":
            result["s"] += 0.001
        elif defect == "nonfinite":
            result["F_s"][:] = np.nan
        elif defect == "endpoint":
            result["F_s"] = np.arange(5, dtype=float)
        elif defect == "missing_counts":
            del result["n_samples_uncorrelated"]
        else:
            del result["adjacent_overlap"]
        return result

    monkeypatch.setattr(fes, "fes_mbar", estimator)
    result = fes.analyze_fes_blocks(*inputs)
    assert not result["block_valid"].any()
    assert np.isnan(result["block_barriers"]).all()
    assert all(result["block_failure_messages"])


def test_disabled_block_analysis_never_calls_estimator(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("block estimator should not be called")

    monkeypatch.setattr(fes, "fes_mbar", forbidden)
    assert fes.analyze_fes_blocks(None, None, None, None, {"convergence_blocks": 0}) == {}


@pytest.mark.parametrize("count", [-1, 1, 2.5, True, "4"])
def test_invalid_block_count_is_rejected(count):
    with pytest.raises(ValueError, match="convergence_blocks"):
        fes.analyze_fes_blocks(None, None, None, None, {"convergence_blocks": count})
