import pytest
import yaml

from fescout.config import load_config
from fescout.defaults import deep_merge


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


def test_explicit_fes_temperature_is_respected_with_warning(tmp_path):
    import warnings
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg(engine={"temperature_K": 350.0},
                                         fes={"temperature_K": 310.0})))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cfg = load_config(str(p))
    assert cfg["fes"]["temperature_K"] == 310.0          # explicit user value kept
    assert any("temperature" in str(x.message) for x in w)  # but the mismatch is warned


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
