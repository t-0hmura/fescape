import pytest
import yaml

from fescout.cvsetup import load_config, build_cvset, resolve_ml_atoms
from fescout.engine_defaults import merged
from fescout.cv import CVSet


def test_build_cvset():
    cvs = build_cvset([{"kind": "distance", "atoms": [[0, 1]], "name": "d"},
                       {"kind": "torsion", "atoms": [[0, 1, 2, 3]]}])
    assert isinstance(cvs, CVSet) and len(cvs) == 2 and cvs.names[0] == "d"


def test_resolve_ml_atoms_list():
    assert resolve_ml_atoms([0, 1, 2, 3], "ignored.prmtop") == [0, 1, 2, 3]


def test_merged_precedence_and_none_skip():
    assert merged({"a": 1, "b": 2}, {"b": 3}, {"a": None}) == {"a": 1, "b": 3}


def test_load_config_missing_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"topology": "t", "reactant": "r"}))  # no cvs
    with pytest.raises(ValueError):
        load_config(str(p))


def test_load_config_needs_endpoints(tmp_path):
    p = tmp_path / "c.yaml"
    # cvs present but neither a product structure nor explicit endpoint CVs
    p.write_text(yaml.safe_dump({"topology": "t", "reactant": "r",
                                 "cvs": [{"kind": "distance", "atoms": [[0, 1]]}]}))
    with pytest.raises(ValueError):
        load_config(str(p))


def test_load_config_ok_with_cv_endpoints(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"topology": "t", "reactant": "r",
                                 "cvs": [{"kind": "distance", "atoms": [[0, 1]]}],
                                 "reactant_cv": [1.4], "product_cv": [3.0]}))
    cfg = load_config(str(p))
    assert cfg["reactant_cv"] == [1.4]
