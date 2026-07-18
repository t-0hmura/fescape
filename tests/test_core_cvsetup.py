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


def test_resolve_ml_atoms_rejects_unknown_spec():
    with pytest.raises(ValueError):
        resolve_ml_atoms({"bogus": 1}, "ignored.prmtop")


# --- Phase-3 selection helpers: duck-typed mock parm (no ParmEd / no coordinates needed) ---
class _MockAtom:
    def __init__(self, idx, name, z, residue):
        self.idx, self.name, self.atomic_number, self.residue = idx, name, z, residue


class _MockRes:
    def __init__(self, name):
        self.name = name


class _MockBond:
    def __init__(self, a1, a2):
        self.atom1, self.atom2 = a1, a2


class _MockParm:
    def __init__(self, atoms, bonds):
        self.atoms, self.bonds = atoms, bonds


def _ala():
    # Amber alanine: backbone N,H,CA,HA,C,O + side chain CB,HB1..3 (0-based idx).
    r = _MockRes("ALA")
    names = [("N", 7), ("H", 1), ("CA", 6), ("HA", 1), ("CB", 6), ("HB1", 1),
             ("HB2", 1), ("HB3", 1), ("C", 6), ("O", 8)]
    return [_MockAtom(i, n, z, r) for i, (n, z) in enumerate(names)]


def test_exclude_backbone_keeps_side_chain_only():
    from fescout.cvsetup import _exclude_backbone
    parm = _MockParm(_ala(), [])
    kept = _exclude_backbone(parm, list(range(10)))
    kept_names = {parm.atoms[i].name for i in kept}
    assert kept_names == {"CB", "HB1", "HB2", "HB3"}   # N,H,CA,HA,C,O all removed


def test_exclude_backbone_proline_keeps_ring_n_ca():
    from fescout.cvsetup import _exclude_backbone
    r = _MockRes("PRO")
    names = [("N", 7), ("CA", 6), ("HA", 1), ("CB", 6), ("CG", 6), ("CD", 6), ("C", 6), ("O", 8)]
    atoms = [_MockAtom(i, n, z, r) for i, (n, z) in enumerate(names)]
    kept = {atoms[i].name for i in _exclude_backbone(_MockParm(atoms, []), list(range(len(atoms))))}
    assert {"N", "CA"} <= kept          # ring atoms retained (deleting them would split the ring)
    assert "C" not in kept and "O" not in kept   # only the carbonyl is trimmed


def test_exclude_backbone_never_trims_ligand():
    from fescout.cvsetup import _exclude_backbone
    r = _MockRes("PRE")   # non-standard -> ligand
    atoms = [_MockAtom(0, "C1", 6, r), _MockAtom(1, "N", 7, r), _MockAtom(2, "O", 8, r)]
    assert _exclude_backbone(_MockParm(atoms, []), [0, 1, 2]) == [0, 1, 2]


def test_carbon_frontier_gate_silent_on_cc(recwarn):
    from fescout.cvsetup import _carbon_frontier_gate
    r = _MockRes("ALA")
    a = [_MockAtom(0, "CB", 6, r), _MockAtom(1, "CA", 6, r)]   # ML={0}, MM={1}: clean Cα-Cβ
    _carbon_frontier_gate(_MockParm(a, [_MockBond(a[0], a[1])]), [0])
    assert len(recwarn) == 0


def test_carbon_frontier_gate_warns_on_peptide_cn():
    from fescout.cvsetup import _carbon_frontier_gate
    r = _MockRes("ALA")
    a = [_MockAtom(0, "N", 7, r), _MockAtom(1, "C", 6, r)]     # ML={0}, MM={1}: peptide C-N
    with pytest.warns(UserWarning, match="not a single C-C"):
        _carbon_frontier_gate(_MockParm(a, [_MockBond(a[0], a[1])]), [0])


def test_carbon_frontier_gate_raises_on_bond_to_hydrogen():
    from fescout.cvsetup import _carbon_frontier_gate
    r = _MockRes("ALA")
    a = [_MockAtom(0, "CB", 6, r), _MockAtom(1, "HB1", 1, r)]  # ML={0}, MM={1}: cut a C-H bond
    with pytest.raises(ValueError, match="hydrogen"):
        _carbon_frontier_gate(_MockParm(a, [_MockBond(a[0], a[1])]), [0])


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
