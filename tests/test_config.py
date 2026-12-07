import pytest
import yaml

from fescape.config import load_config
from fescape.defaults import deep_merge


def _min_cfg(**extra):
    cfg = {
        "topology": "system.prmtop",
        "reactant": "r.rst7",
        "product": "p.rst7",
        "ml_region": [0, 1, 2],
        "cvs": [{"kind": "distance", "atoms": [[0, 1]], "name": "cv0"}],
    }
    cfg.update(extra)
    return cfg


def test_deep_merge_recurses_and_preserves_siblings():
    base = {"minimize": {"steps": 5000}, "temperature_K": 300.0}
    out = deep_merge(base, {"minimize": {"steps": 100}})
    assert out["minimize"]["steps"] == 100      # override wins
    assert out["temperature_K"] == 300.0        # sibling preserved
    assert base["minimize"]["steps"] == 5000    # base not mutated


def test_committor_time_converts_to_steps_once(tmp_path):
    p = tmp_path / 'system.yaml'
    p.write_text(yaml.safe_dump(_min_cfg(engine={'timestep_fs': .5},
                                         committor={'max_time_ps': 2.3})))
    cfg = load_config(str(p))
    assert cfg['committor']['max_steps'] == 4600
    assert cfg['committor']['check_every'] == 1
    assert cfg['committor']['n_shot_points'] == 50


@pytest.mark.parametrize('settings', [
    {'n_shot_points': 0}, {'n_shots': True}, {'selection_width': 0},
    {'max_time_ps': -1}, {'max_time_ps': 1, 'max_steps': 100}, {'source': 'latest'},
])
def test_committor_bad_settings_fail_before_md(tmp_path, settings):
    p = tmp_path / 'system.yaml'
    p.write_text(yaml.safe_dump(_min_cfg(committor=settings)))
    with pytest.raises(ValueError, match='committor'):
        load_config(str(p))


def test_deep_merge_returns_independent_copy():
    # mutating a nested dict/list in the merged result must NOT leak back into the base defaults
    base = {"a": {"x": 1}, "lst": [1, 2]}
    out = deep_merge(base, {"b": 2})
    out["a"]["x"] = 999
    out["lst"].append(3)
    assert base["a"]["x"] == 1           # base nested dict untouched
    assert base["lst"] == [1, 2]         # base list untouched


def test_two_loads_are_isolated(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg()))
    c1 = load_config(str(p))
    c1["md"]["minimize"]["steps"] = 123           # mutate the first load
    c2 = load_config(str(p))
    assert c2["md"]["minimize"]["steps"] == 5000  # second load unaffected (no shared defaults)


def test_fes_temperature_syncs_to_engine(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg(engine={"temperature_K": 350.0})))
    cfg = load_config(str(p))
    # MBAR must analyze at the sampling temperature: fes temp follows engine temp when unset by the user
    assert cfg["fes"]["temperature_K"] == 350.0


def test_bias_only_mbar_rejects_different_temperature(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg(engine={"temperature_K": 350.0},
                                         fes={"temperature_K": 310.0})))
    with pytest.raises(ValueError, match='bias-only MBAR'):
        load_config(str(p))


def test_load_config_fills_defaults(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg()))
    cfg = load_config(str(p))
    # default blocks are merged in
    assert cfg["md"]["minimize"]["steps"] == 5000
    assert cfg["engine"]["precision"] == "auto"        # MLIP precision; auto => fp32 for all backends (MD)
    assert cfg["engine"]["md_precision"] == "auto"     # OpenMM platform precision (double for ML/MM)
    assert cfg["smwst"]["n_images"] == 16


def test_load_config_user_overrides_merge_deep(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg(engine={"mlip": "uma"},
                                         md={"minimize": {"steps": 42}})))
    cfg = load_config(str(p))
    assert cfg["engine"]["mlip"] == "uma"          # user value
    assert cfg["engine"]["precision"] == "auto"    # default kept (deep merge)
    assert cfg["md"]["minimize"]["steps"] == 42    # user value
    assert cfg["md"]["temperature_K"] == 300.0     # default kept


@pytest.mark.parametrize("missing", ["topology", "reactant", "product", "ml_region", "cvs"])
def test_load_config_missing_required_key(tmp_path, missing):
    d = _min_cfg()
    d.pop(missing)
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_config(str(p))


def test_load_config_resolves_relative_paths(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg()))
    cfg = load_config(str(p))
    # relative inputs are resolved against the config directory
    assert cfg["topology"] == str(tmp_path / "system.prmtop")
    assert cfg["reactant"] == str(tmp_path / "r.rst7")
    assert cfg["_root"] == str(tmp_path)


def test_load_config_keeps_absolute_paths(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg(topology="/abs/system.prmtop")))
    cfg = load_config(str(p))
    assert cfg["topology"] == "/abs/system.prmtop"


def _write(tmp_path, cfg):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def test_reject_misspelled_engine_key(tmp_path):
    # a typo'd engine.charge would otherwise be dropped and charge silently stay 0 -> wrong electronics
    with pytest.raises(ValueError, match="charg"):
        load_config(_write(tmp_path, _min_cfg(engine={"charg": -2})))


def test_reject_unknown_key_in_any_block(tmp_path):
    with pytest.raises(ValueError, match="n_iteration"):
        load_config(_write(tmp_path, _min_cfg(smwst={"n_iteration": 200})))   # correct key is n_iterations


def test_valid_engine_and_sampling_keys_accepted(tmp_path):
    # the real keys (charge/spin/ml_model + sampling) must pass the unknown-key guard
    cfg = load_config(_write(tmp_path, _min_cfg(
        engine={"mlip": "uma", "ml_model": "uma-s-1p2", "charge": -2, "spin": 1},
        smwst={"n_images": 8, "n_iterations": 20}, fes={"window_steps": 1000})))
    assert cfg["engine"]["charge"] == -2 and cfg["smwst"]["n_images"] == 8


def test_seed_initialization_defaults_and_validation(tmp_path):
    cfg = load_config(_write(tmp_path, _min_cfg()))
    assert cfg["swarm"]["initialize_method"] == "steered_md"
    assert cfg["swarm"]["steer_steps"] > 0
    assert 0 < cfg["swarm"]["seed_max_spacing_fraction"] < 1

    with pytest.raises(ValueError, match="initialize_method"):
        load_config(_write(tmp_path, _min_cfg(swarm={"initialize_method": "quench"})))
    with pytest.raises(ValueError, match="steer_stages"):
        load_config(_write(tmp_path, _min_cfg(
            swarm={"steer_steps": 10, "steer_stages": 11})))
    with pytest.raises(ValueError, match="seed_max_spacing_fraction"):
        load_config(_write(tmp_path, _min_cfg(
            swarm={"seed_max_spacing_fraction": -0.1})))


def test_mbar_acceptance_defaults_and_validation(tmp_path):
    cfg = load_config(_write(tmp_path, _min_cfg()))
    assert cfg["fes"]["decorrelate"] is True
    assert cfg["fes"]["min_effective_samples"] >= 1
    assert cfg["fes"]["min_neighbor_overlap"] == pytest.approx(0.03)
    assert cfg["fes"]["require_internal_maximum"] is True

    with pytest.raises(ValueError, match="min_effective_samples"):
        load_config(_write(tmp_path, _min_cfg(
            fes={"min_effective_samples": 0})))
    with pytest.raises(ValueError, match="min_neighbor_overlap"):
        load_config(_write(tmp_path, _min_cfg(
            fes={"min_neighbor_overlap": 1.0})))
    with pytest.raises(ValueError, match="decorrelate"):
        load_config(_write(tmp_path, _min_cfg(
            fes={"decorrelate": "yes"})))


@pytest.mark.parametrize("cvs", [
    [{"kind": "distance", "atoms": [[0, 1], [2, 3]]}],       # distance wants 1 group
    [{"kind": "distance", "atoms": [[0, 1, 2]]}],            # distance group needs 2 indices
    [{"kind": "torsion", "atoms": [[0, 1, 2]]}],             # torsion group needs 4
    [{"kind": "distance_difference", "atoms": [[0, 1]]}],    # needs 2 groups
    [{"kind": "bogus", "atoms": [[0, 1]]}],                  # unknown kind
])
def test_reject_bad_cv_arity(tmp_path, cvs):
    with pytest.raises(ValueError):
        load_config(_write(tmp_path, _min_cfg(cvs=cvs)))


def test_accept_valid_cv_kinds(tmp_path):
    cvs = [{"kind": "distance", "atoms": [[0, 1]], "name": "d"},
           {"kind": "distance_difference", "atoms": [[0, 1], [2, 3]]},
           {"kind": "torsion", "atoms": [[0, 1, 2, 3]]}]
    cfg = load_config(_write(tmp_path, _min_cfg(cvs=cvs)))
    assert len(cfg["cvs"]) == 3


def test_method_defaults_to_oniom(tmp_path):
    cfg = load_config(_write(tmp_path, _min_cfg()))
    assert cfg["engine"]["method"] == "oniom"          # subtractive ONIOM is the default


def test_method_qmmm_accepted(tmp_path):
    cfg = load_config(_write(tmp_path, _min_cfg(engine={"method": "qmmm"})))
    assert cfg["engine"]["method"] == "qmmm"


def test_embedding_defaults_to_mechanical(tmp_path):
    cfg = load_config(_write(tmp_path, _min_cfg()))
    assert cfg["engine"]["embedding"] == "mechanical"


def test_nonmechanical_embedding_rejected_at_config_load(tmp_path):
    with pytest.raises(ValueError, match="embedding"):
        load_config(_write(tmp_path, _min_cfg(engine={
            "method": "qmmm", "embedding": "electrostatic",
        })))


def test_dft_qmmm_defaults_to_electrostatic_embedding(tmp_path):
    cfg = load_config(_write(tmp_path, _min_cfg(engine={"mlip": "dft", "charge": 0})))
    assert cfg["engine"]["embedding"] == "electrostatic"
    cfg = load_config(_write(tmp_path, _min_cfg(engine={"mlip": "dft", "charge": 0, "embedding": "mechanical",
                                                        "dft": {"conv_tol": 1e-9}})))
    assert cfg["engine"]["embedding"] == "mechanical"


@pytest.mark.parametrize("engine, match", [
    ({"mlip": "dft", "precision": "fp32"}, "fp64"),
    ({"mlip": "dft", "mlip_compile": True}, "mlip_compile"),
    ({"mlip": "dft", "ml_model": "wb97m-v"}, "functional/basis"),
    ({"mlip": "dft", "dft": {"conv_tol": -1}}, "conv_tol"),
    ({"mlip": "dft", "dft": {"basis": "def2-svp"}}, "engine.dft"),
    ({"mlip": "dft", "device": "cpu"}, "device"),
    ({"mlip": "dft", "embedding": "electrostatic", "ml_long_range": True, "method": "qmmm"}, "ml_long_range"),
    ({"mlip": "uma", "dft": {"conv_tol": 1e-9}}, "engine.dft"),
    ({"mlip": "dft", "dft": {"solvent": "water"}}, "QM-only"),
    ({"mlip": "dft", "dft": {"solvent_model": "cosmo"}}, "solvent_model"),
])
def test_dft_engine_settings_rejected_at_config_load(tmp_path, engine, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, _min_cfg(engine={"charge": 0, **engine})))


def test_dft_implicit_solvent_accepted_for_qm_only(tmp_path):
    cfg = load_config(_write(tmp_path, _min_cfg(engine={"mlip": "dft", "mode": "ml", "charge": 0,
                                                        "dft": {"solvent": "water", "solvent_model": "pcm"}})))
    assert cfg["engine"]["dft"] == {"solvent": "water", "solvent_model": "pcm"}


def test_method_unknown_rejected(tmp_path):
    with pytest.raises(ValueError, match="method"):
        load_config(_write(tmp_path, _min_cfg(engine={"method": "bogus"})))


def test_mbar_device_defaults_to_auto(tmp_path):
    cfg = load_config(_write(tmp_path, _min_cfg()))
    assert cfg["fes"]["mbar_device"] == "auto"     # robust CPU solve; GPU is explicit opt-in


@pytest.mark.parametrize("dev", ["gpu", "cpu", "auto"])
def test_mbar_device_accepted(tmp_path, dev):
    cfg = load_config(_write(tmp_path, _min_cfg(fes={"mbar_device": dev})))
    assert cfg["fes"]["mbar_device"] == dev


def test_mbar_device_unknown_rejected_at_load(tmp_path):
    # a bad device must fail at load, not after 15 h of sampling when the MBAR solve finally runs
    with pytest.raises(ValueError, match="mbar_device"):
        load_config(_write(tmp_path, _min_cfg(fes={"mbar_device": "tpu"})))


def test_configure_mbar_device_sets_jax_env(monkeypatch):
    from fescape.fes import _configure_mbar_device
    # cpu -> force the CPU platform; preallocation off either way so MBAR coexists with the resident MLIP
    monkeypatch.delenv("JAX_PLATFORM_NAME", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    _configure_mbar_device("cpu")
    assert __import__("os").environ["JAX_PLATFORM_NAME"] == "cpu"
    assert __import__("os").environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    # gpu/auto -> do NOT pin the platform to cpu (let jax pick the GPU); preallocation still off
    monkeypatch.setenv("JAX_PLATFORM_NAME", "cpu")
    _configure_mbar_device("gpu")
    assert "JAX_PLATFORM_NAME" not in __import__("os").environ
    assert __import__("os").environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    with pytest.raises(ValueError, match="mbar_device"):
        _configure_mbar_device("tpu")


def test_app_engine_defaults_do_not_shadow_the_library_defaults():
    """defaults.ENGINE_KW is deep-merged into the config and therefore WINS over
    engine_defaults.ENGINE_KW. Restating a literal there once pinned timestep_fs at 1.0 while the engine
    layer declared 0.5, so an unconstrained ML/MM run silently used the wrong timestep."""
    from fescape.defaults import ENGINE_KW as APP
    from fescape.engine_defaults import ENGINE_KW as LIB
    for key, value in APP.items():
        assert key in LIB, f"{key} is surfaced by the app layer but unknown to the engine layer"
        assert value == LIB[key], f"{key}: app default {value!r} shadows engine default {LIB[key]!r}"


def test_mlmm_engine_defaults_are_constraint_free():
    """ML/MM defaults leave the solute and all water flexible at a sub-femtosecond timestep."""
    from fescape.engine_defaults import ENGINE_KW as LIB
    from fescape.backends import resolve_rigid_water
    assert LIB["constraints"] == "None"
    assert LIB["rigid_water"] == "auto"
    assert resolve_rigid_water(LIB) is False
    assert resolve_rigid_water({"mlip": "mm"}) is True
    assert LIB["timestep_fs"] <= 0.5


def test_ml_region_union_is_sorted_deduplicated_and_spans_endpoints(monkeypatch, tmp_path):
    """A coordinate-based ml_region resolved from the reactant alone leaves out anything that only comes
    into contact later; the union keeps the set fixed AND complete. Sorting matters because the ONIOM model
    system is a parmed slice in topology order."""
    import fescape.config as C
    r, p = tmp_path / "r.rst7", tmp_path / "p.rst7"
    r.write_text(""); p.write_text("")
    seen = {}

    def fake_resolve(spec, topo, coords=None):
        seen[coords] = True
        return [7, 3, 1] if coords == str(r) else [9, 3]      # deliberately unsorted, overlapping
    monkeypatch.setattr("fescape.cvsetup.resolve_ml_atoms", fake_resolve)

    cfg = {"ml_region": {"within": 4.0, "of": {"resname": ["LIG"]}}, "topology": "t.parm7",
           "reactant": str(r), "product": str(p)}
    with pytest.warns(UserWarning, match="different atom counts per endpoint"):
        out = C._resolve_ml_region_union(cfg)
    assert out == [1, 3, 7, 9]
    assert seen == {str(r): True, str(p): True}


def test_ml_region_non_coordinate_selector_uses_reactant_only(monkeypatch, tmp_path):
    """resname/amber_mask/list selectors do not depend on geometry — resolving them twice is wasted work."""
    import fescape.config as C
    calls = []

    def fake_resolve(spec, topo, coords=None):
        calls.append(coords)
        return [5, 2]
    monkeypatch.setattr("fescape.cvsetup.resolve_ml_atoms", fake_resolve)
    cfg = {"ml_region": {"resname": ["SAM"]}, "topology": "t.parm7",
           "reactant": "r.rst7", "product": "p.rst7"}
    assert C._resolve_ml_region_union(cfg) == [2, 5]
    assert calls == ["r.rst7"]


@pytest.mark.parametrize("fes,match", [
    ({"window_force": 0}, "window_force"),
    ({"window_force": -10}, "window_force"),
    ({"window_steps": 0}, "window_steps"),
    ({"window_equil_steps": -1}, "window_equil_steps"),
    ({"sample_stride": 0}, "sample_stride"),
    ({"record_stride": -1}, "record_stride"),
    ({"energy_stride": -1}, "energy_stride"),
    ({"record_stride": 0, "energy_stride": 10}, "requires"),
    ({"window_steps_by_index": [100, 200]}, "must be a map"),
    ({"window_steps_by_index": {"bad": 100}}, "nonnegative integer"),
    ({"window_steps_by_index": {2: 100, "2": 200}}, "repeats logical window"),
    ({"n_bins_s": 2}, "n_bins_s"),
    ({"pcv_lambda": 0}, "pcv_lambda"),
])
def test_fes_step_and_stride_domains_are_validated(tmp_path, fes, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, _min_cfg(fes=fes)))


@pytest.mark.parametrize("value", [0, -1, float("nan"), True, "60"])
def test_seed_restraint_force_must_be_positive_and_finite(tmp_path, value):
    with pytest.raises(ValueError, match="restraint_force_k"):
        load_config(_write(tmp_path, _min_cfg(restraint_force_k=value)))


@pytest.mark.parametrize("block,value,match", [
    ("engine", 0, "engine.temperature_K"),
    ("md", -1, "md.temperature_K"),
    ("fes", float("nan"), "fes.temperature_K"),
])
def test_sampling_temperatures_must_be_positive_and_finite(tmp_path, block, value, match):
    kwargs = {block: {"temperature_K": value}}
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, _min_cfg(**kwargs)))
