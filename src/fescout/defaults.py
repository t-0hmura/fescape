"""Single source of truth for fescout defaults (mdflow-style). Merged with system.yaml.

fescout owns the MM-prep blocks (md.*) + orchestration; the engine/smwst/swarm/fes blocks are passed
straight through to the built-in SMwST/FES engine.
"""
from __future__ import annotations

import copy
from typing import Any, Dict

# Swarm/umbrella CV restraint force constant (kcal/mol per CV-unit^2); single-sourced here.
RESTRAINT_FORCE_K: float = 60.0

# MM endpoint-prep stages (OpenMM, full periodic PME box, nothing frozen).
MD_KW: Dict[str, Any] = {
    "minimize": {"steps": 5000},
    "equilibrate": {
        # NVT heat then NPT with DESCENDING positional restraints on solute heavy atoms (kcal/mol/Ang^2).
        # Positional restraints (a harmonic tether) are fine — this is NOT freezing (mass-0).
        "nvt_ps": 50.0,
        "restraint_weights": [10.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1],
        "per_stage_ps": 25.0,
        "timestep_fs": 2.0,
    },
    "release": {"ps": 200.0, "timestep_fs": 2.0},  # restraint-free MD to relax to the equilibrated state
    "temperature_K": 300.0,
    "pressure_bar": 1.0,
    "friction_per_ps": 1.0,
    "nonbonded_cutoff_nm": 1.0,
    # equilibration positional-restraint selection: "solute_heavy" (all non-solvent heavy atoms;
    # "protein_heavy" is a kept alias for the same selection) or "none" (unrestrained equilibration).
    "restraint_mask": "solute_heavy",
    # FREEZE the ML/reactive region (particle mass 0) through ALL of MM prep so only the solvent relaxes.
    # This is what actually holds a reactant's not-yet-formed bond — the MM bonded force overpowers any soft
    # restraint. MM PREP ONLY (the FES never freezes). Set false to use the soft ml_restraint_k instead.
    "freeze_ml_region": True,
    # soft positional restraint (kcal/mol/Ang^2) used only when freeze_ml_region is false.
    "ml_restraint_k": 10.0,
    # optional harmonic distance restraints during MM prep: [{atoms: [i, j], k: <kcal/mol/Ang^2>, r0: opt}]
    # r0 defaults to each endpoint's own input distance (reactant holds its value, product holds its own).
    "restraints": None,
}

# ML/MM engine defaults (deep-merged over engine_defaults.ENGINE_KW, then over the user's engine block).
# precision "auto" => fp32 MLIP for all backends (MD; no Hessian here); md_precision "auto" => double
# for ML/MM, mixed for a pure mm run. See fescout.backends.
ENGINE_KW: Dict[str, Any] = {"mlip": "mace", "method": "oniom", "precision": "auto", "md_precision": "auto", "platform": "auto",
                             "timestep_fs": 1.0, "temperature_K": 300.0}
SMWST_KW: Dict[str, Any] = {"n_images": 16, "n_iterations": 60}
SWARM_KW: Dict[str, Any] = {"n_swarm": 20, "swarm_steps": 20, "equil_steps": 2000}
# record_stride: energy + structure are recorded every N production steps (string & umbrella), feeding
# TS extraction and the committor shooting ensemble.
FES_KW: Dict[str, Any] = {"window_force": 60.0, "window_steps": 200000, "window_equil_steps": 20000,
                          "n_bins_s": 50, "record_stride": 10, "mbar_device": "auto"}
# committor (the `ts` command): shoot unbiased trajectories from the TS, classify into the R / P basins.
COMMITTOR_KW: Dict[str, Any] = {"n_shots": 100, "max_steps": 5000, "check_every": 50, "n_shot_points": 1,
                                "basin_R": None, "basin_P": None}


def deep_merge(base: dict, override: dict | None) -> dict:
    """Recursively merge override into a DEEP copy of base (override wins; nested dicts merged).

    Deep-copying keeps each loaded config independent of the module-level defaults (and of other loads
    in the same process): mutating a returned nested dict/list never leaks back into the defaults."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
