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


def resolve_ml_atoms(spec, topology: str) -> List[int]:
    """The reactive (ML) region. spec: list of 0-based atom indices | {amber_mask: ":1-3"} | {residues: [1,2]}.

    ``residues`` and ParmEd's ``amber_mask`` ``:N`` both select the N-th residue by its 1-based SEQUENTIAL
    position, which is NOT necessarily the PDB residue number — prefer an explicit 0-based index list when
    the numbering is ambiguous (it is the one form that needs no topology)."""
    if isinstance(spec, (list, tuple)):
        return [int(a) for a in spec]
    parmed = _parmed()
    if isinstance(spec, dict) and "amber_mask" in spec:
        parm = parmed.load_file(topology)
        mask = parmed.amber.AmberMask(parm, spec["amber_mask"])
        return [i for i, sel in enumerate(mask.Selection()) if sel]
    if isinstance(spec, dict) and "residues" in spec:
        # 1-based SEQUENTIAL residue position (like amber_mask ":N"), NOT the PDB residue number: in a
        # solvated system waters/ions repeat residue numbers, so matching res.number over-selects.
        parm = parmed.load_file(topology)
        resids = set(int(r) for r in spec["residues"])
        return [a.idx for res in parm.residues if res.idx + 1 in resids for a in res.atoms]
    raise ValueError(f"unrecognized ml_region spec: {spec!r}")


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

# reactive (ML) region: an amber mask, a list of 0-based indices, or {residues: [...]}
ml_region: {amber_mask: ":LIG"}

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
