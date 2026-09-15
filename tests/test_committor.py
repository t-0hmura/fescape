"""Committor basin logic (pure) + shooting on the MockEngine."""
import numpy as np
import pytest

from fescout.committor import in_basin


def test_in_basin_single_condition():
    names = ["phi", "psi"]
    assert in_basin(np.array([-1.5, 0.0]), {"cv": "phi", "op": "<", "val": -1.0}, names)
    assert not in_basin(np.array([0.0, 0.0]), {"cv": "phi", "op": "<", "val": -1.0}, names)


def test_in_basin_and_of_conditions():
    names = ["phi", "psi"]
    b = [{"cv": "phi", "op": ">", "val": 0.5}, {"cv": "psi", "op": "<", "val": 0.0}]
    assert in_basin(np.array([1.0, -1.0]), b, names)
    assert not in_basin(np.array([1.0, 1.0]), b, names)        # psi fails


def test_in_basin_by_index():
    assert in_basin(np.array([2.0]), {"cv": 0, "op": ">", "val": 1.0}, ["x"])


def test_in_basin_bad_op_raises():
    with pytest.raises(ValueError):
        in_basin(np.array([0.0]), {"cv": 0, "op": "~", "val": 0.0}, ["x"])


def test_shoot_committor_rejects_nonpositive_check_every():
    # validated before any engine use, so no swarmfes needed
    from fescout.committor import shoot_committor
    with pytest.raises(ValueError):
        shoot_committor(None, None, None, {}, {}, n_shots=1, max_steps=10, check_every=0,
                        logger=lambda *_: None)


def test_shoot_committor_rejects_overlapping_basins():
    pytest.importorskip('fescout')
    from fescout.cv import CollectiveVariable, CVSet
    from fescout.engines.mock import MockEngine, double_well
    from fescout.committor import shoot_committor
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    eng = MockEngine(cvset, potential=double_well(4.0), z0=np.array([0.0]), dt=5e-3)
    bR = {"cv": "x", "op": "<", "val": 0.5}     # overlap with bP on (-0.5, 0.5)
    bP = {"cv": "x", "op": ">", "val": -0.5}
    with pytest.raises(ValueError):
        shoot_committor(eng, cvset, np.array([0.0]), bR, bP, n_shots=2, max_steps=50, check_every=5,
                        logger=lambda *_: None)


def test_shoot_commits_to_starting_basin():
    pytest.importorskip('fescout')
    from fescout.cv import CollectiveVariable, CVSet
    from fescout.engines.mock import MockEngine, double_well
    from fescout.committor import shoot_committor
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    eng = MockEngine(cvset, potential=double_well(5.0), z0=np.array([1.0]), dt=5e-3)
    bR = {"cv": "x", "op": "<", "val": -0.8}
    bP = {"cv": "x", "op": ">", "val": 0.8}
    res = shoot_committor(eng, cvset, np.array([1.0]), bR, bP, n_shots=8, max_steps=50,
                          check_every=5, logger=lambda *_: None)
    assert res["pB"] > 0.8 and res["n_P"] >= 6                 # starts in P well -> commits to P


def test_committor_balanced_at_symmetric_barrier():
    pytest.importorskip('fescout')
    from fescout.cv import CollectiveVariable, CVSet
    from fescout.engines.mock import MockEngine, double_well
    from fescout.committor import shoot_committor
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    eng = MockEngine(cvset, potential=double_well(4.0), z0=np.array([0.0]), dt=5e-3)
    bR = {"cv": "x", "op": "<", "val": -0.8}
    bP = {"cv": "x", "op": ">", "val": 0.8}
    res = shoot_committor(eng, cvset, np.array([0.0]), bR, bP, n_shots=40, max_steps=600,
                          check_every=10, logger=lambda *_: None)
    assert res["n_uncommitted"] == 0                          # all commit within max_steps
    assert 0.25 < res["pB"] < 0.75                            # symmetric barrier -> pB ~ 0.5


def test_committor_distribution_spans_basins():
    pytest.importorskip('fescout')
    from fescout.cv import CollectiveVariable, CVSet
    from fescout.engines.mock import MockEngine, double_well
    from fescout.committor import committor_distribution
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    eng = MockEngine(cvset, potential=double_well(4.0), dt=5e-3)
    bR = {"cv": "x", "op": "<", "val": -0.8}
    bP = {"cv": "x", "op": ">", "val": 0.8}
    points = [np.array([-1.0]), np.array([0.0]), np.array([1.0])]   # R well, barrier, P well
    res = committor_distribution(eng, cvset, points, bR, bP, n_shots=8, max_steps=500,
                                 check_every=10, logger=lambda *_: None)
    assert res["n_points"] == 3 and len(res["pB_distribution"]) == 3
    assert res["pB_distribution"][0] < 0.3                    # deep R -> pB ~ 0
    assert res["pB_distribution"][2] > 0.7                    # deep P -> pB ~ 1
    assert np.isfinite(res["pB_mean"])


class _ScriptedEngine:
    """A cell-changing engine with known first-hitting outcomes and observable shooting starts."""

    def __init__(self, outcomes, box=None):
        self.outcomes = outcomes
        self.box = None if box is None else np.array(box, float)
        self.shot = -1
        self.starts = []
        self.chunks = []
        self.biased = True

    def get_box(self):
        return self.box

    def set_box(self, box):
        self.box = np.array(box, float)

    def set_positions(self, positions):
        self.positions = np.array(positions, float)
        self.z = 0.0

    def clear_restraints(self):
        self.biased = False

    def thermalize(self, seed):
        assert not self.biased
        self.shot += 1
        self.starts.append((self.positions.copy(), None if self.box is None else self.box.copy()))

    def cv(self):
        return np.array([self.z])

    def run(self, steps):
        assert not self.biased
        self.chunks.append(steps)
        self.z = {"R": -1.0, "P": 1.0, "U": 0.0}[self.outcomes[self.shot]]
        if self.box is not None:
            self.box *= 1.1  # a later shot must not inherit the last shot's evolved box


def _scripted_distribution(engine, points, n_shots):
    from types import SimpleNamespace
    from fescout.committor import committor_distribution

    return committor_distribution(
        engine, SimpleNamespace(names=["x"]), points,
        {"cv": "x", "op": "<", "val": -0.8}, {"cv": "x", "op": ">", "val": 0.8},
        n_shots=n_shots, max_steps=7, check_every=4, logger=lambda *_: None)


def test_each_shot_restores_its_own_coordinates_and_cell():
    boxes = [np.diag([10.0, 11.0, 12.0]), np.array([[20., 0, 0], [2., 21., 0], [1., 3., 22.]])]
    points = [{"positions_ang": np.full((2, 3), i), "box_ang": boxes[i], "frame": 3 + i}
              for i in range(2)]
    eng = _ScriptedEngine(["R", "P", "R", "P"], box=np.eye(3) * 99.)
    result = _scripted_distribution(eng, points, 2)
    for shot, (pos, box) in enumerate(eng.starts):
        assert np.array_equal(pos, points[shot // 2]["positions_ang"])
        assert np.array_equal(box, boxes[shot // 2])
    assert [p["frame"] for p in result["per_point"]] == [3, 4]
    assert np.array_equal(result["per_point"][1]["box_ang"], boxes[1])
    assert result["per_point"][1]["outcomes"] == ["R", "P"]


def test_legacy_coordinate_points_share_original_cell_across_all_shots():
    initial = np.eye(3) * 10.
    eng = _ScriptedEngine(["P"] * 4, box=initial)
    _scripted_distribution(eng, [np.zeros((1, 3)), np.ones((1, 3))], 2)
    assert all(np.array_equal(box, initial) for _, box in eng.starts)


def test_periodic_recorded_point_requires_its_box():
    eng = _ScriptedEngine(["P"], box=np.eye(3) * 10.)
    with pytest.raises(ValueError, match="no recorded box"):
        _scripted_distribution(eng, [{"positions_ang": np.zeros((1, 3)), "box_ang": None}], 1)


def test_pooled_half_from_zero_and_one_points_is_not_ts_validation():
    eng = _ScriptedEngine(["R"] * 20 + ["P"] * 20)
    result = _scripted_distribution(eng, [np.zeros(1), np.ones(1)], 20)
    assert result["pB_mean"] == 0.5
    assert result["pB_distribution"] == [0.0, 1.0]
    assert result["pB_std"] == 0.5
    assert result["assessment"]["status"] == "heterogeneous_committors"
    assert result["assessment"]["n_points_ci95_below_half"] == 1
    assert result["assessment"]["n_points_ci95_above_half"] == 1
    assert result["assessment"]["dynamical_tse_validated"] is False


def test_censoring_does_not_make_conditional_half_a_validated_committor():
    eng = _ScriptedEngine(["P", "R"] + ["U"] * 18)
    result = _scripted_distribution(eng, [np.zeros(1)], 20)
    point = result["per_point"][0]
    assert point["pB"] == 0.5
    assert point["committed_fraction"] == 0.1
    assert point["censored_fraction"] == 0.9
    assert point["pB_censoring_bounds"] == [0.05, 0.95]
    assert point["outcome_steps"] == [4, 4] + [7] * 18
    assert result["assessment"]["status"] == "censored_inconclusive"
    assert result["assessment"]["dynamical_tse_validated"] is False


def test_half_with_wide_wilson_interval_is_only_compatible():
    result = _scripted_distribution(_ScriptedEngine(["P", "R"]), [np.zeros(1)], 2)
    assert result["assessment"]["status"] == "compatible_but_unvalidated"
    assert result["assessment"]["max_pointwise_ci95_width"] > 0.8
    assert result["assessment"]["dynamical_tse_validated"] is False


def test_all_censored_points_preserve_missing_committor_estimate():
    result = _scripted_distribution(_ScriptedEngine(["U"] * 3), [np.zeros(1)], 3)
    assert np.isnan(result["pB_mean"])
    assert result["per_point"][0]["pB_censoring_bounds"] == [0.0, 1.0]
    assert result["assessment"]["status"] == "insufficient_data"
    assert result["assessment"]["n_points_without_committed_shots"] == 1
