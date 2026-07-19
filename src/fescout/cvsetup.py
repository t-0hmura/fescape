"""Run configuration: YAML loading and the helpers that turn config into runtime objects.

A run config (YAML) looks like:

    topology: system.prmtop
    reactant: reactant.rst7
    product:  product.rst7
    ml_region: {amber_mask: ":352"}        # or a list of 0-based atom indices, or {residues: [...]}
    restraint_force_k: 30.0                 # SMwST CV restraint (kcal/mol per CV-unit^2)
    cvs:
      - {kind: distance, atoms: [[10, 25]], name: form_CO}
      - {kind: distance, atoms: [[10, 40]], name: break_CC}
    engine: {mlip: mace, ml_model: MACE-OMOL-0, charge: 0, spin: 1, precision: auto, temperature_K: 300}
    smwst: {n_images: 20, n_iterations: 100}
    swarm: {n_swarm: 20, swarm_steps: 10, equil_steps: 1000}
    fes:   {window_force: 20.0, window_steps: 100000, n_bins_s: 50}
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from .cv import CollectiveVariable, CVSet


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    for key in ("topology", "reactant", "cvs"):
        if key not in cfg:
            raise ValueError(f"config missing required key: {key!r}")
    # end points come from a product structure OR explicit CV values (reactant_cv/product_cv)
    has_cv = cfg.get("reactant_cv") is not None and cfg.get("product_cv") is not None
    if "product" not in cfg and not has_cv:
        raise ValueError("config needs 'product' (a structure) or both 'reactant_cv' and 'product_cv'")
    return cfg


def build_cvset(specs: List[dict]) -> CVSet:
    cvs = []
    for sp in specs:
        atoms = [tuple(int(a) for a in grp) for grp in sp["atoms"]]
        kw = {k: sp[k] for k in ("name", "r0", "nn", "mm", "period") if k in sp}
        cvs.append(CollectiveVariable(sp["kind"], atoms, **kw))
    return CVSet(cvs)


def _parmed():
    try:
        import parmed
        return parmed
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "swarmfes needs parmed for topology/coordinate handling — it is in environment.yml "
            "(`conda env create -f environment.yml`). Missing: " + str(exc)
        ) from exc


def resolve_ml_atoms(spec, topology: str, coords: str | None = None) -> List[int]:
    """Resolve the reactive (ML) region to a sorted list of 0-based atom indices.

    ``spec`` is one of:
      - ``[i, j, ...]``                 explicit 0-based indices (needs no topology; the user owns them)
      - ``{amber_mask: ":352"}``        ParmEd Amber mask
      - ``{residues: [8, 9]}``          1-based SEQUENTIAL residue positions (NOT PDB numbers)
      - ``{ligand: true}``              every non-standard residue (not amino acid / ion / water) — the substrate
      - ``{resname: ["LIG", ...]}``     residues by name
      - ``{within: 3.0, of: <center>}`` whole residues with any atom within X Å of the center; ``of`` is any
                                        of the above selectors (default center: ``{ligand: true}``). Needs coords.
      - ``{model_pdb: "ml.pdb"}``       atoms matching a carved ML-region PDB by coordinate proximity. Needs coords.

    ``exclude_backbone: true`` (on any residue-based form) deletes protein main-chain atoms so only side chains
    stay ML — turning a whole-residue cut (a polar peptide C-N) into a clean Cα-Cβ C-C cut for the link-H
    (PRO/HYP keep their ring N/Cα). After resolving, boundary bonds are checked: a non-C-C cut warns (works,
    but poorer link-H chemistry), a frontier bond to H raises (an impossible cut)."""
    if isinstance(spec, (list, tuple)):
        return [int(a) for a in spec]
    _KNOWN = {"amber_mask", "residues", "ligand", "resname", "within", "model_pdb"}
    if not isinstance(spec, dict) or not (set(spec) & _KNOWN):
        raise ValueError(f"unrecognized ml_region spec: {spec!r} (expected a list of indices or a dict with "
                         f"one of {sorted(_KNOWN)})")

    parmed = _parmed()
    parm = parmed.load_file(topology, xyz=coords) if coords else parmed.load_file(topology)

    exclude_backbone = bool(spec.get("exclude_backbone", False))
    atoms = _select_ml_atoms(parm, spec, topology, coords)
    if exclude_backbone:
        atoms = _exclude_backbone(parm, atoms)
    atoms = sorted(set(int(a) for a in atoms))
    if not atoms:
        # An empty ML region from a SELECTOR is always a mistake — a mistyped amber_mask/resname, or PDB
        # residue numbers passed to {residues} (which wants 1-based SEQUENTIAL positions). Left unguarded it
        # runs a full ML/MM campaign with a 0-atom ML region (a mislabeled MM run carrying a nonzero charge).
        # (An explicit empty LIST is the pure-MM case and returns earlier, so this only fires on a selector.)
        raise ValueError(
            f"ml_region {spec!r} resolved to 0 atoms — check the selector: a mistyped amber_mask/resname, or "
            f"PDB residue numbers where {{residues}} expects 1-based sequential positions. For a pure-MM run "
            f"set engine.mlip: mm and omit ml_region."
        )
    _carbon_frontier_gate(parm, atoms)
    return atoms


def _select_ml_atoms(parm, spec: dict, topology: str, coords: str | None) -> List[int]:
    """Primary selector (before backbone trim / gate). See resolve_ml_atoms for the accepted forms."""
    import parmed as _pmd
    if "amber_mask" in spec:
        mask = _pmd.amber.AmberMask(parm, spec["amber_mask"])
        return [i for i, sel in enumerate(mask.Selection()) if sel]
    if "residues" in spec:
        # 1-based SEQUENTIAL residue position (like amber_mask ":N"), NOT the PDB residue number: in a
        # solvated system waters/ions repeat residue numbers, so matching res.number over-selects.
        resids = set(int(r) for r in spec["residues"])
        return [a.idx for res in parm.residues if res.idx + 1 in resids for a in res.atoms]
    if spec.get("ligand"):
        return _ligand_atoms(parm)
    if "resname" in spec:
        names = spec["resname"]
        names = [names] if isinstance(names, str) else names
        return _resname_atoms(parm, names)
    if "model_pdb" in spec:
        if coords is None:
            raise ValueError("ml_region {model_pdb} needs the reactant coordinates to match atoms.")
        path = spec["model_pdb"]
        return _model_pdb_atoms(parm, path)
    if "within" in spec:
        if coords is None:
            raise ValueError("ml_region {within} needs the reactant coordinates for the distance search.")
        center = _select_ml_atoms(parm, spec.get("of", {"ligand": True}), topology, coords) \
            if isinstance(spec.get("of", {"ligand": True}), dict) else \
            [int(a) for a in spec["of"]]
        return _within_atoms(parm, center, float(spec["within"]))
    raise ValueError(f"unrecognized ml_region spec: {spec!r}")


def _ligand_atoms(parm) -> List[int]:
    from .resdata import ION, STANDARD_AA, WATER
    out = []
    for res in parm.residues:
        n = res.name.upper()
        if n not in STANDARD_AA and n not in ION and n not in WATER:
            out += [a.idx for a in res.atoms]
    if not out:
        raise ValueError("ml_region {ligand: true} found no non-standard residue (amino acid / ion / water "
                         "only). Name the substrate explicitly with {resname: [...]} or an index list.")
    return out


def _resname_atoms(parm, names) -> List[int]:
    want = {str(n).upper() for n in names}
    out = [a.idx for res in parm.residues if res.name.upper() in want for a in res.atoms]
    if not out:
        raise ValueError(f"ml_region {{resname: {list(names)}}} matched no residue.")
    return out


def _within_atoms(parm, center_idx, radius: float) -> List[int]:
    """Whole residues having ANY atom within ``radius`` Å of ANY center atom (the center residues, at
    distance 0, are always included)."""
    from scipy.spatial import cKDTree
    if parm.coordinates is None:
        raise ValueError("ml_region {within} needs coordinates.")
    xyz = np.asarray(parm.coordinates, float)
    center = xyz[list(center_idx)]
    tree = cKDTree(xyz)
    near = set()
    for hit in tree.query_ball_point(center, radius):
        near.update(int(i) for i in hit)
    sel_res = {parm.atoms[i].residue.idx for i in near}
    return [a.idx for res in parm.residues if res.idx in sel_res for a in res.atoms]


def _model_pdb_atoms(parm, pdb_path: str) -> List[int]:
    """Map every atom of a carved ML-region PDB onto the full system by nearest-coordinate match (the PDB is
    a subset of the reactant geometry, so each atom coincides with exactly one full-system atom)."""
    from scipy.spatial import cKDTree
    if parm.coordinates is None:
        raise ValueError("ml_region {model_pdb} needs the reactant coordinates.")
    model = _parmed().load_file(pdb_path)
    if model.coordinates is None:
        raise ValueError(f"ml_region {{model_pdb: {pdb_path!r}}} has no coordinates.")
    full = np.asarray(parm.coordinates, float)
    mxyz = np.asarray(model.coordinates, float)
    dist, idx = cKDTree(full).query(mxyz, k=1)
    eps = 1e-2  # Å; the model PDB is carved from the reactant, so matches are exact bar float round-trip
    bad = int(np.count_nonzero(dist > eps))
    if bad:
        raise ValueError(
            f"ml_region {{model_pdb: {pdb_path!r}}}: {bad}/{len(mxyz)} atoms did not coincide with a full-system "
            f"atom within {eps} Å (max {float(dist.max()):.3f} Å). The PDB must be carved from the reactant "
            f"geometry (same coordinates), not a re-optimized or differently-numbered structure."
        )
    return sorted(set(int(i) for i in idx))


def _exclude_backbone(parm, atom_indices) -> List[int]:
    """Drop protein main-chain atoms from the selection so only side chains remain (ligand/ion/water are
    never trimmed). PRO/HYP keep their ring N/Cα so the ring is not cut in two."""
    from .resdata import BACKBONE_ATOMS, RING_BACKBONE_KEEP, RING_KEEP_ATOMS, STANDARD_AA
    keep = []
    for i in atom_indices:
        a = parm.atoms[int(i)]
        rn = a.residue.name.upper()
        if rn not in STANDARD_AA:
            keep.append(int(i))                      # ligand / ion / water: never trim
            continue
        an = a.name.upper()
        if rn in RING_BACKBONE_KEEP:
            if an not in RING_KEEP_ATOMS and an in BACKBONE_ATOMS:
                continue                             # PRO/HYP: delete only the carbonyl C/O/OXT
        elif an in BACKBONE_ATOMS:
            continue
        keep.append(int(i))
    return keep


def _carbon_frontier_gate(parm, ml_atoms) -> None:
    """Warn on each ML/MM boundary bond that is not a single C-C cut (works, but a polar/heteroatom cut is
    poorer link-H chemistry); raise on a frontier bond to hydrogen (an impossible place to cap)."""
    ml = set(int(a) for a in ml_atoms)
    for b in parm.bonds:
        i, j = b.atom1.idx, b.atom2.idx
        if (i in ml) == (j in ml):
            continue
        ml_a, mm_a = (b.atom1, b.atom2) if i in ml else (b.atom2, b.atom1)
        z_ml, z_mm = ml_a.atomic_number, mm_a.atomic_number
        if z_ml == 1 or z_mm == 1:
            raise ValueError(
                f"ML/MM boundary bond {ml_a.name}(Z={z_ml})--{mm_a.name}(Z={z_mm}) severs a bond to hydrogen: "
                f"a link-H cannot cap this. Adjust the ML region so boundaries fall on heavy-atom (ideally "
                f"C-C) single bonds."
            )
        if not (z_ml == 6 and z_mm == 6):
            warnings.warn(
                f"ML/MM boundary bond {ml_a.name}(Z={z_ml})--{mm_a.name}(Z={z_mm}) is not a single C-C bond; "
                f"the link-H forces are still exact, but a polar/heteroatom cut is poorer QM/MM practice. "
                f"Consider exclude_backbone (Cα-Cβ cuts) or adjust the ML region.",
                stacklevel=2,
            )


def read_positions_ang(coord_path: str, topology: str) -> np.ndarray:
    """Return coordinates (N,3) in Angstrom via parmed (handles rst7/inpcrd/pdb/ncrst)."""
    parm = _parmed().load_file(topology, xyz=coord_path)
    if parm.coordinates is None:
        raise ValueError(f"no coordinates read from {coord_path}")
    return np.asarray(parm.coordinates, float)


TEMPLATE = """\
# swarmfes run config (template). Atom indices are 0-based into the prmtop.
topology: system.prmtop
reactant: reactant.rst7
product:  product.rst7

# reactive (ML) region. Any of:
#   [12, 13, ...]                         explicit 0-based indices
#   {amber_mask: ":LIG"}                  ParmEd Amber mask     {residues: [8, 9]}  (1-based SEQUENTIAL)
#   {ligand: true}                        the substrate (every non amino-acid / ion / water residue)
#   {resname: [SAM, GPP]}                 by residue name
#   {within: 3.0, of: {ligand: true}}     whole residues within 3 A of the center (of = any selector)
#   {model_pdb: ml.pdb}                   atoms matching a carved ML-region PDB (reactant coordinates)
# add `exclude_backbone: true` to keep only side chains (Ca-Cb link-H cuts) on protein residues.
ml_region: {ligand: true}

restraint_force_k: 30.0   # SMwST CV restraint, kcal/mol per CV-unit^2

cvs:
  - {kind: distance, atoms: [[0, 1]], name: cv0}
  - {kind: distance, atoms: [[2, 3]], name: cv1}

engine:
  mlip: mace               # mace | uma | orb | mm  (mm = pure MM, no ML)
  ml_model: MACE-OMOL-0    # backend default; uma: uma-s-1p2 | orb: orb_v3_conservative_omol
  precision: auto          # MLIP model precision: auto (per-backend) | fp32 | fp64
  md_precision: auto       # OpenMM platform precision: auto (double for ML/MM, mixed for mm) | double | mixed
  temperature_K: 300.0
  charge: 0                # ML-region TOTAL charge (all backends read it via atoms.info)
  spin: 1                  # ML-region spin multiplicity
  # task: omol             # UMA task head

smwst: {n_images: 20, n_iterations: 100, converge_rms_cv: 0.02}
swarm: {n_swarm: 20, swarm_steps: 10, equil_steps: 1000}
fes:   {window_force: 20.0, window_steps: 100000, window_equil_steps: 10000, n_bins_s: 50}
"""
