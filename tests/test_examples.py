"""Validate the shipped example/*.yaml against the real config validators so they cannot schema-rot.

Thin-CI-runnable (only pyyaml + the pure config validators — no OpenMM/parmed/MLIP): parses each example,
checks the ml_region selector grammar and the CV kind/arity with the SAME checks load_config applies."""
import glob
import os

import pytest
import yaml

from fescape.config import _validate_cvs
from fescape.cvsetup import resolve_ml_atoms

_KNOWN_SELECTORS = {"amber_mask", "residues", "ligand", "resname", "within", "model_pdb"}
_EXAMPLES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), os.pardir, "example", "*.yaml")))


@pytest.mark.parametrize("path", _EXAMPLES, ids=[os.path.basename(p) for p in _EXAMPLES])
def test_example_config_is_valid(path):
    cfg = yaml.safe_load(open(path))
    assert "topology" in cfg and "reactant" in cfg and "cvs" in cfg, f"{path}: missing a required key"
    _validate_cvs(cfg["cvs"])                       # the real CV kind/arity validator (raises on rot)

    ml = cfg.get("ml_region")
    if ml is None:
        assert cfg["engine"]["mlip"] == "mm", f"{path}: ml_region omitted but not a pure-mm run"
    elif isinstance(ml, (list, tuple)):
        assert all(isinstance(i, int) for i in ml)  # explicit index list
    else:
        assert isinstance(ml, dict) and (set(ml) & _KNOWN_SELECTORS), \
            f"{path}: ml_region {ml} is not a recognized selector"


def test_examples_exist():
    assert _EXAMPLES, "no example/*.yaml found"


def test_resolve_ml_atoms_list_form_needs_no_topology():
    # the list form must stay topology-free (an example/quickstart can use it with no parm7 present)
    assert resolve_ml_atoms([3, 1, 2], "does-not-exist.prmtop") == [3, 1, 2]
