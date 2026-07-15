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


def test_load_config_fills_defaults(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg()))
    cfg = load_config(str(p))
    # default blocks are merged in
    assert cfg["md"]["minimize"]["steps"] == 5000
    assert cfg["engine"]["precision"] == "fp64"
    assert cfg["smwst"]["n_images"] == 16


def test_load_config_user_overrides_merge_deep(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(_min_cfg(engine={"mlip": "uma"},
                                         md={"minimize": {"steps": 42}})))
    cfg = load_config(str(p))
    assert cfg["engine"]["mlip"] == "uma"          # user value
    assert cfg["engine"]["precision"] == "fp64"    # default kept (deep merge)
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
