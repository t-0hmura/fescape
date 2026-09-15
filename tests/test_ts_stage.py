"""Committor-stage reporting keeps candidate provenance and pointwise finite-time evidence."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("n_points", [1, 2])
def test_stage_persists_censoring_and_candidate_status(tmp_path, monkeypatch, n_points):
    from fescout import cvsetup
    from fescout.stages import ts

    method_dir = tmp_path / "d_umbrella"
    method_dir.mkdir()
    (method_dir / "ts.rst7").write_text("candidate\n")
    (method_dir / "ts_meta.json").write_text(json.dumps({
        "ts.rst7": {"candidate_kind": "projected_pmf_maximum", "scientific_status": "candidate",
                    "barrier_s": 0.5, "dynamical_tse_validated": False}}))

    class UncommittedEngine:
        def __init__(self, *args, **kwargs):
            self.box = np.eye(3) * 10.

        def close(self):
            pass

        def build(self, **kwargs):
            pass

        def get_box(self):
            return self.box

        def set_box(self, box):
            self.box = np.array(box, float)

        def set_positions(self, positions):
            pass

        def clear_restraints(self):
            pass

        def thermalize(self, seed):
            pass

        def run(self, steps):
            self.box *= 1.1

        def cv(self):
            return np.zeros(1)

    monkeypatch.setitem(sys.modules, "fescout.engines.openmm_nnpmm",
                        SimpleNamespace(OpenMMEngine=UncommittedEngine))
    monkeypatch.setattr(cvsetup, "build_cvset", lambda specs: SimpleNamespace(names=["x"]))
    monkeypatch.setattr(cvsetup, "read_positions_ang", lambda *args: np.zeros((2, 3)))
    points = [{"positions_ang": np.zeros((2, 3)), "box_ang": np.eye(3) * (20. + i),
               "frame": i, "s_frame": 0.5, "barrier_s": 0.5} for i in range(n_points)]
    monkeypatch.setattr(ts, "select_shooting_points", lambda *args, **kwargs: points)
    config = {"cvs": [], "topology": "unused.prmtop", "ml_region": [], "engine": {},
              "committor": {"n_shot_points": n_points, "n_shots": 3, "max_steps": 7, "check_every": 4,
                            "basin_R": {"cv": "x", "op": "<", "val": -0.8},
                            "basin_P": {"cv": "x", "op": ">", "val": 0.8}}}
    path = ts.run_committor_stage(config, tmp_path, logger=lambda *_: None)
    # Strict JSON: missing estimates are null, never bare NaN.
    data = json.loads(path.read_text(), parse_constant=lambda value: pytest.fail(value))["committor"][0]
    assert data["candidate"]["scientific_status"] == "candidate"
    assert data["scientific_status"] == "committor_screen"
    assert data["assessment"]["dynamical_tse_validated"] is False
    assert data["assessment"]["status"] == "insufficient_data"
    assert data["n_shot_points_used"] == n_points
    per_point = data["per_point"] if n_points > 1 else [data]
    for i, point in enumerate(per_point):
        assert point["pB"] is None
        assert point["pB_ci95"] == [None, None]
        assert point["committed_fraction"] == 0.0
        assert point["pB_censoring_bounds"] == [0.0, 1.0]
        assert point["outcomes"] == ["U"] * 3
        assert point["outcome_steps"] == [7] * 3
        expected_box = np.eye(3) * (20. + i) if n_points > 1 else np.eye(3) * 10.
        assert np.array_equal(point["box_ang"], expected_box)
