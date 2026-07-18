"""Force-field / water-model smoke for fescout's ML/MM engine — self-contained beyond the built systems.

The only thing that varies across force fields for the engine is **virtual sites**: OPC is 4-point (an EPW
massless virtual site per water); OPC3 / TIP3P are 3-point (none). This builds nothing itself — run
``ff_water_models_build.sh`` first (needs AmberTools/tleap) — then, for each system, puts the ACE-ALA-NME
solute plus a few nearby whole waters in the ML region and asserts the discriminator:

  - OPC (4-point)      -> the ML waters' EPW virtual sites are excluded from the ML potential (a warning is
                          emitted) AND the MD runs finite;
  - OPC3 / TIP3P (3pt) -> the MD runs finite with NO virtual-site-exclusion warning (clean 3-point path).

Not a CI test (needs AmberTools to build + a GPU/ML env to run):
    conda activate swarmfes  # (or swarmfes-uma)
    python tests/smoke/ff_water_models.py [SYSTEMS_DIR]   # default: this file's directory
"""
import glob
import os
import sys
import warnings

import numpy as np
import parmed as pmd

from fescout.cv import CollectiveVariable, CVSet
from fescout.cvsetup import resolve_ml_atoms
from fescout.engines.openmm_nnpmm import OpenMMEngine

# (system tag, has 4-point virtual sites)
CASES = [("ff19SB_opc", True), ("ff19SB_opc3", False), ("ff14SB_tip3p", False)]


def run_case(sysdir, tag, has_vsites):
    parm7 = os.path.join(sysdir, f"{tag}.parm7")
    rst7 = os.path.join(sysdir, f"{tag}.rst7")
    parm = pmd.load_file(parm7)
    n_vs_total = sum(1 for a in parm.atoms if a.atomic_number == 0)

    # ML = ACE-ALA-NME solute + nearby whole waters (within 3.5 A of ALA). Whole waters -> no boundary bond,
    # isolating the water-model handling from the link-H path (validated separately in test_backend_smoke).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ML = resolve_ml_atoms({"within": 3.5, "of": {"resname": ["ALA"]}}, parm7, coords=rst7)
    ml_vs = sum(1 for i in ML if parm.atoms[i].atomic_number == 0)
    ml_waters = {parm.atoms[i].residue.idx for i in ML if parm.atoms[i].residue.name in ("WAT", "HOH")}

    # neutral dipeptide + waters -> charge 0; spin parity from the real (non-virtual) ML electrons.
    sumZ = sum(parm.atoms[i].atomic_number for i in ML)   # virtual sites are Z=0, already excluded
    charge, spin = 0, (1 if sumZ % 2 == 0 else 2)

    eng = OpenMMEngine(CVSet([CollectiveVariable("distance", [(ML[0], ML[1])])]),
                       parm7, ML, coords=rst7, engine_kw={"mlip": "mace", "charge": charge, "spin": spin})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        eng.build()
    vs_warn = any("virtual site" in str(x.message) for x in w)
    eng.run(3)
    finite = bool(np.all(np.isfinite(eng.get_positions())))

    if has_vsites:
        ok = finite and ml_vs > 0 and vs_warn
        note = "EPW excluded + runs" if ok else "FAIL (want EPW-in-ML + exclusion warning + finite MD)"
    else:
        ok = finite and not vs_warn
        note = "clean 3-point + runs" if ok else "FAIL (3-point should run with no virtual-site warning)"
    print(f"[{tag}] EPW(system)={n_vs_total} ML={len(ML)} (waters={len(ml_waters)}, EPW-in-ML={ml_vs}) "
          f"platform={eng.platform_name} finite={finite} vs_warn={vs_warn} -> {'PASS' if ok else 'FAIL'} ({note})")
    return ok


def main():
    sysdir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    if not glob.glob(os.path.join(sysdir, "*.parm7")):
        raise SystemExit(f"no systems in {sysdir} — run ff_water_models_build.sh first")
    results = {tag: run_case(sysdir, tag, hv) for tag, hv in CASES}
    print("=> FF/WATER-MODEL SMOKE:", "ALL PASS" if all(results.values()) else "FAIL")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
