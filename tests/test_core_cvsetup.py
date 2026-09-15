import pytest

from fescout.cvsetup import build_cvset, resolve_ml_atoms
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


def test_formal_region_charge_from_residue_tables():
    # residue formal charges give an INTEGER ML charge even when the region cuts side chains, where a
    # partial-charge sum would not: ASP(-1, table) + MG(+2, ion) + LIG(ligand -> round of its partials).
    from fescout.cvsetup import formal_region_charge

    class _Res:
        def __init__(self, idx, name):
            self.idx, self.name, self.atoms = idx, name, []

    class _At:
        def __init__(self, idx, res, charge=0.0, z=6):
            self.idx, self.residue, self.charge, self.atomic_number = idx, res, charge, z

    class _P:
        def __init__(self, residues):
            self.residues = residues
            self.atoms = [a for r in residues for a in r.atoms]

    asp = _Res(0, "ASP"); asp.atoms = [_At(0, asp, -0.3), _At(1, asp, -0.7)]   # side chain only, partials -1.0
    mg = _Res(1, "MG"); mg.atoms = [_At(2, mg, 2.0, 12)]
    lig = _Res(2, "LIG"); lig.atoms = [_At(3, lig, -1.4), _At(4, lig, -0.6)]   # non-standard -> round(-2.0)
    parm = _P([asp, mg, lig])
    # region touching all three residues -> ASP(-1) + MG(+2) + LIG(-2) = -1 (integer)
    assert formal_region_charge(parm, [0, 2, 3]) == -1
    # a ligand-charge override wins over the rounded partials
    assert formal_region_charge(parm, [0, 2, 3], ligand_charges={"LIG": -3}) == -2


def test_within_excludes_solvent_water():
    """The {within} radius must NOT sweep solvent water into the ML region: an MLIP cannot carry a water
    virtual site (OPC EPW), and splitting the water double-counts its electrostatics in the ONIOM subtraction.
    The whole water residue (incl. its EPW) is dropped, with a warning; nearby protein/ligand stay."""
    pmd = pytest.importorskip("parmed")
    import numpy as np
    from fescout.cvsetup import _within_atoms

    s = pmd.Structure()
    for name, z, resname, resnum in [("C1", 6, "LIG", 1),
                                     ("O", 8, "WAT", 2), ("H1", 1, "WAT", 2),
                                     ("H2", 1, "WAT", 2), ("EPW", 0, "WAT", 2),
                                     ("CA", 6, "ALA", 3), ("CB", 6, "ALA", 3)]:
        s.add_atom(pmd.Atom(name=name, atomic_number=z), resname, resnum)
    s.coordinates = np.array([[0, 0, 0], [1.5, 0, 0], [2.0, 0.5, 0], [2.0, -0.5, 0],
                              [2.2, 0, 0], [1.0, 1.0, 0], [1.5, 1.5, 0]], float)
    with pytest.warns(UserWarning, match="water"):
        sel = _within_atoms(s, [0], 3.0)               # center on the ligand carbon
    names = {s.atoms[i].name for i in sel}
    assert names == {"C1", "CA", "CB"}                  # ligand + protein kept
    assert not any(s.atoms[i].residue.name == "WAT" for i in sel)   # the whole water (incl. EPW) is gone


def test_reject_virtual_sites_raises_on_extra_point():
    """The safety net: a virtual site brought into the ML region by an explicit selector (e.g. resname naming
    an OPC water) is rejected — an MLIP has no such particle, so it cannot replace the complete region
    Hamiltonian. No virtual site -> silent pass."""
    from fescout.cvsetup import _reject_virtual_sites

    class _R:
        def __init__(self, idx, name):
            self.idx, self.name = idx, name

    wat = _R(5, "WAT")
    good = [_MockAtom(0, "O", 8, wat), _MockAtom(1, "H1", 1, wat)]
    _reject_virtual_sites(_MockParm(good, []), [0, 1])          # real atoms only -> no error
    withvs = good + [_MockAtom(2, "EPW", 0, wat)]               # atomic_number 0 = virtual site
    with pytest.raises(ValueError, match="virtual-site"):
        _reject_virtual_sites(_MockParm(withvs, []), [0, 1, 2])


def _periodic_selection_structure(positions, box):
    pmd = pytest.importorskip("parmed")
    s = pmd.Structure()
    for name, residue, number in [("C1", "LIG", 1), ("CA", "ALA", 2),
                                   ("CB", "ALA", 2), ("CA", "GLY", 3)]:
        s.add_atom(pmd.Atom(name=name, atomic_number=6), residue, number)
    s.coordinates = positions
    if box is not None:
        s.box_vectors = box * pmd.unit.angstrom
    return s


def test_within_uses_periodic_distance_and_keeps_whole_residues():
    import numpy as np
    from fescout.cvsetup import _within_atoms

    box = np.eye(3) * 10
    positions = np.array([[0.1, 0, 0], [9.7, 0, 0], [8.7, 0, 0], [5, 0, 0]], dtype=float)
    structure = _periodic_selection_structure(positions, box)
    assert _within_atoms(structure, [0], 0.5) == [0, 1, 2]
    structure.coordinates = positions + np.array([[1, -1, 0], [-2, 0, 1], [-2, 0, 1], [0, 2, 1]]) @ box
    assert _within_atoms(structure, [0], 0.5) == [0, 1, 2]
    structure.coordinates = positions
    structure.box = None
    assert _within_atoms(structure, [0], 0.5) == [0]


def test_within_skew_cell_uses_cartesian_mic_after_fractional_search():
    import numpy as np
    from fescout.cvsetup import _within_atoms

    box = np.array([[10.0, 0, 0], [4.0, 8.0, 0], [2.0, 1.0, 9.0]])
    positions = np.array([[0, 0, 0], [0.49, 0.49, 0], [0.49, 0.49, 0.49],
                          [0.49, 0.49, 0.49]]) @ box
    structure = _periodic_selection_structure(positions, box)
    # The nearest image is 4.98 A, although fractional rounding gives 7.90 A.
    assert _within_atoms(structure, [0], 5.0) == [0, 1, 2]
    structure.box = None
    assert _within_atoms(structure, [0], 5.0) == [0]


def test_endpoint_selection_uses_each_box_and_retains_sorted_union(monkeypatch, tmp_path):
    import numpy as np
    import fescout.cvsetup as C
    from fescout.config import _resolve_ml_region_union

    pmd = pytest.importorskip("parmed")
    reactant, product = tmp_path / "R.rst7", tmp_path / "P.rst7"
    reactant.touch()
    product.touch()
    positions = np.array([[0.1, 0, 0], [9.7, 0, 0], [8.7, 0, 0], [11.8, 0, 0]])
    structures = {str(reactant): _periodic_selection_structure(positions, np.eye(3) * 10),
                  str(product): _periodic_selection_structure(positions, np.eye(3) * 12)}
    from types import SimpleNamespace
    loader = SimpleNamespace(load_file=lambda topology, xyz: structures[xyz], unit=pmd.unit)
    monkeypatch.setattr(C, "_parmed", lambda: loader)
    config = {"topology": "same.prmtop", "reactant": str(reactant), "product": str(product),
              "ml_region": {"within": 0.5, "of": [0]}}
    assert C.resolve_ml_atoms(config["ml_region"], config["topology"], str(reactant)) == [0, 1, 2]
    assert C.resolve_ml_atoms(config["ml_region"], config["topology"], str(product)) == [0, 3]
    with pytest.warns(UserWarning, match="union"):
        assert _resolve_ml_region_union(config) == [0, 1, 2, 3]


def test_read_state_preserves_skew_cell_and_positions_wrapper(monkeypatch):
    import numpy as np
    import fescout.cvsetup as C
    from types import SimpleNamespace

    pmd = pytest.importorskip("parmed")
    box = np.array([[10.0, 0, 0], [4.0, 8.0, 0], [2.0, 1.0, 9.0]])
    positions = np.arange(12, dtype=float).reshape(4, 3)
    structure = _periodic_selection_structure(positions, box)
    calls = []

    def load_file(topology, xyz):
        calls.append((topology, xyz))
        return structure

    monkeypatch.setattr(C, "_parmed", lambda: SimpleNamespace(load_file=load_file, unit=pmd.unit))
    got_pos, got_box = C.read_state_ang("state.rst7", "system.parm7")
    np.testing.assert_array_equal(got_pos, positions)
    np.testing.assert_allclose(got_box, box, atol=1e-12)
    np.testing.assert_array_equal(C.read_positions_ang("state.rst7", "system.parm7"), positions)
    assert calls == [("system.parm7", "state.rst7"), ("system.parm7", "state.rst7")]
    structure.box = None
    assert C.read_state_ang("state.rst7", "system.parm7")[1] is None
