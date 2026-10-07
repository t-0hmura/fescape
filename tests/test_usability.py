"""Early input errors, finite-shot diagnostic scope and warning-free result handling."""
import json
import warnings

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from scipy.stats import binomtest

from fescape.cli import TEMPLATE, main
from fescape.config import load_config


def config_file(tmp_path, **extra):
    doc = yaml.safe_load(TEMPLATE)
    doc["ml_region"] = [0, 1]
    doc.update(extra)
    path = tmp_path / "system.yaml"
    path.write_text(yaml.safe_dump(doc))
    return str(path)


def test_template_uses_the_library_backend_and_method():
    from fescape.backends import DEFAULT_MODEL, resolve_mlip
    from fescape.engine_defaults import ENGINE_KW
    engine = yaml.safe_load(TEMPLATE)["engine"]
    assert engine["mlip"] == resolve_mlip(None)
    assert engine["ml_model"] == DEFAULT_MODEL[engine["mlip"]]
    for key, value in engine.items():
        if key not in {"mode", "charge", "spin", "ml_model"}:
            assert value == ENGINE_KW[key], key


@pytest.mark.parametrize("preparation", ["auto", "input"])
def test_empty_ml_region_fails_before_endpoint_prep(tmp_path, preparation):
    path = config_file(tmp_path, ml_region=[], md={"preparation": preparation})
    with pytest.raises(ValueError, match="nonempty proper subset"):
        load_config(path)


def test_full_ml_region_is_rejected_at_config_load(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from fescape.config import _validate_atom_indices
    topology = tmp_path / "fake.parm7"
    topology.touch()
    monkeypatch.setitem(sys.modules, "parmed", SimpleNamespace(
        load_file=lambda _: SimpleNamespace(atoms=[0, 1])))
    with pytest.raises(ValueError, match="proper subset"):
        _validate_atom_indices({"topology": str(topology), "cvs": [], "ml_region": [0, 1],
                                "engine": {"mode": "mlmm"}})


@pytest.mark.parametrize("mode,value,expected", [
    ("mlmm", "auto", False), ("ml", "auto", False), ("mm", "auto", True),
    ("mlmm", False, False), ("mlmm", True, True), ("mm", False, False)])
def test_rigid_water_resolution(mode, value, expected):
    from fescape.backends import resolve_rigid_water
    assert resolve_rigid_water({"mode": mode, "rigid_water": value}) is expected


@pytest.mark.parametrize("settings,match", [
    ({"rigid_water": "yes"}, "rigid_water"), ({"constraints": "SHAKE"}, "constraints")])
def test_invalid_constraint_settings_fail_early(settings, match):
    from fescape.backends import validate_engine
    with pytest.raises(ValueError, match=match):
        validate_engine(settings)


def test_explicit_mlmm_constraints_warn_and_are_honored():
    from fescape.backends import validate_engine, resolve_rigid_water
    cfg = {"mode": "mlmm", "rigid_water": True}
    with pytest.warns(UserWarning, match="flexible water"):
        validate_engine(cfg)
    assert resolve_rigid_water(cfg) is True


def test_sampling_model_compares_resolved_water_constraints(tmp_path):
    from fescape.cv import CVSet
    from fescape.stages.ts import _verify_sampling_model
    cfg = {"engine": {"mode": "mlmm"}, "ml_region": [0], "topology": "unused"}
    metadata = tmp_path / "engine.json"
    metadata.write_text(json.dumps({"engine": {"mode": "mlmm", "rigid_water": True}, "ml_atoms": [0]}))
    with pytest.raises(ValueError, match="rigid_water"):
        _verify_sampling_model(tmp_path, cfg, CVSet([], allow_empty=True))
    metadata.write_text(json.dumps({"engine": {"mode": "mlmm", "rigid_water": False}, "ml_atoms": [0]}))
    assert _verify_sampling_model(tmp_path, cfg, CVSet([], allow_empty=True)) == "recorded physical settings match"


def test_pointwise_screen_explains_chance_exclusions():
    from fescape.committor import assess_committor_points
    points = []
    for k in [61] * 3 + [50] * 47:
        points.append({"n_P": k, "n_R": 100-k, "n_shots": 100, "n_uncommitted": 0,
                       "n_start_in_basin": 0, "pB_ci95": list(binomtest(k, 100).proportion_ci(method="wilson"))})
    result = assess_committor_points(points)
    assert result["status"] == "pointwise_half_committor_inconsistency"
    assert result["n_points_with_ci95"] == 50
    assert result["expected_pointwise_exclusions_if_all_half"] == pytest.approx(2.84, abs=.05)
    assert "not an ensemble verdict" in result["status_scope"]
    assert "3 of 50" in result["status_note"]
    assert result["dynamical_tse_validated"] is False


@pytest.mark.parametrize("scalar", [.3+0j, .3+1e-16j, .3+1e-3j, np.nan, -0.1, 1.1])
def test_overlap_scalar_preserves_roundoff_and_rejects_invalid_values(scalar):
    from fescape.fes import _mbar_diagnostics
    from types import SimpleNamespace
    mbar = SimpleNamespace(compute_overlap=lambda: {"scalar": scalar, "matrix": np.eye(2)},
                           compute_effective_sample_number=lambda: [100, 100])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if isinstance(scalar, complex) and abs(scalar.imag) < 1e-15:
            assert _mbar_diagnostics(mbar, 2)["overlap_scalar"] == .3
        else:
            with pytest.raises(RuntimeError, match="overlap scalar"):
                _mbar_diagnostics(mbar, 2)


def test_cost_plan_counts_restrained_swarm_replicas_and_window_overrides():
    from fescape.cv import CVSet
    from fescape.fes import planned_production_steps
    from fescape.smwst import SMwSTRunner
    from fescape.string import String
    from fescape.defaults import FES_KW, deep_merge
    doc = yaml.safe_load(TEMPLATE)
    runner = SMwSTRunner(None, CVSet([], allow_empty=True), String(np.zeros((16, 2))), k=60,
                         swarm_kw=doc["swarm"], smwst_kw=doc["smwst"])
    assert runner.max_swarm_steps() == 40_704_000
    assert planned_production_steps(deep_merge(FES_KW, doc["fes"]), 16) == 3_520_000
    assert planned_production_steps({"window_steps": 10, "window_equil_steps": 2,
                                     "window_steps_by_index": {1: 30, "2": 50}}, 3) == 96


def test_md_defaults_to_config_directory_subfolder(tmp_path, monkeypatch):
    import fescape.md
    seen = []
    monkeypatch.setattr(fescape.md, "run_md", lambda cfg, wd, **kwargs: seen.append(wd))
    result = CliRunner().invoke(main, ["md", "-c", config_file(tmp_path), "--steps", "2"])
    assert result.exit_code == 0, result.output
    assert seen == [str(tmp_path / "md")]


@pytest.mark.parametrize("command", ["run", "string", "umbrella", "ts", "minimize"])
def test_cli_displays_runtime_failure_without_traceback(tmp_path, monkeypatch, command):
    import fescape.pipeline
    import fescape.stages.ts
    def fail(*args, **kwargs):
        raise RuntimeError("sampling support rejected")
    for name in ("run_pipeline", "run_umbrella_pipeline", "run_single_stage"):
        monkeypatch.setattr(fescape.pipeline, name, fail)
    monkeypatch.setattr(fescape.stages.ts, "run_committor_stage", fail)
    result = CliRunner().invoke(main, [command, "-c", config_file(tmp_path)])
    assert result.exit_code == 1
    assert result.output.strip() == "Error: sampling support rejected"


def test_degenerate_plots_explain_missing_barrier_and_contour(tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    from fescape.analysis import plot_pmf, plot_fes_2d
    figures = []
    original = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: figures.append(fig) if hasattr(fig, "axes") else original(fig))
    plot_pmf({"s": np.array([.5]), "F_s": np.array([0.])}, tmp_path / "pmf.png")
    plot_fes_2d({"z_grid": [np.array([0.]), np.array([0.])], "F_z": np.zeros((1, 1))}, tmp_path / "fes.png")
    assert "no barrier reported" in figures[0].axes[0].get_title()
    assert "only 1 populated bins" in figures[1].axes[0].texts[0].get_text()
    for figure in figures:
        original(figure)
    assert (tmp_path / "pmf.png").stat().st_size > 0
    assert (tmp_path / "fes.png").stat().st_size > 0


@pytest.mark.parametrize("connected", [False, True])
def test_sparse_fes_explains_empty_contours_and_preserves_drawable_surface(tmp_path, monkeypatch, connected):
    plt = pytest.importorskip("matplotlib.pyplot")
    from fescape.analysis import plot_fes_2d
    figures = []
    original = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: figures.append(fig) if hasattr(fig, "axes") else original(fig))
    F = np.full((4, 4), np.nan)
    rows, columns = ([0, 0, 1, 1], [0, 1, 0, 1]) if connected else ([0, 0, 3, 3], [0, 3, 0, 3])
    F[rows, columns] = [0., 1., 2., 3.]
    plot_fes_2d({"z_grid": [np.arange(4), np.arange(4)], "F_z": F}, tmp_path / "fes.png")
    fig = figures[0]
    try:
        if connected:
            assert len(fig.axes) == 2
            assert any(p.vertices.size for c in fig.axes[0].collections for p in c.get_paths())
            assert not fig.axes[0].texts
        else:
            assert len(fig.axes) == 1
            assert "populated bins do not form a contour" in fig.axes[0].texts[0].get_text()
    finally:
        original(fig)
    assert (tmp_path / "fes.png").stat().st_size > 0
