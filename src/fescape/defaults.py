"""Single source of truth for fescape defaults (mdflow-style). Merged with system.yaml.

fescape owns the MM-prep blocks (md.*) + orchestration; the engine/smwst/swarm/fes blocks are passed
straight through to the built-in SMwST/FES engine.
"""
from __future__ import annotations

import copy
from typing import Any, Dict

from .engine_defaults import (ENGINE_KW as _LIB_ENGINE_KW, SWARM_KW as _LIB_SWARM_KW,
                              FES_KW as _LIB_FES_KW)

# Swarm/umbrella CV restraint force constant (kcal/mol per CV-unit^2); single-sourced here.
RESTRAINT_FORCE_K: float = 60.0

# MM endpoint-prep stages (OpenMM, full periodic PME box, nothing frozen).
MD_KW: Dict[str, Any] = {
    "preparation": "auto",  # auto: MM prep for mm/mlmm, prepared input for ml; input skips MM prep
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

# ML/MM engine defaults surfaced in the app-level config. These are PROJECTED from
# engine_defaults.ENGINE_KW rather than restated: this dict is deep-merged into the loaded config and then
# overlaid onto the engine defaults, so any value written here WINS. Restating a literal here once silently
# pinned timestep_fs at 1.0 while the engine layer declared 0.5 — keep one source of truth.
_ENGINE_SURFACED = (
    "mode", "ensemble", "pressure_bar", "barostat_interval", "ml_long_range", "link_mode",
    "mlip", "method", "embedding", "precision", "mlip_compile", "md_precision",
    "platform", "timestep_fs", "temperature_K", "constraints", "rigid_water",
)
ENGINE_KW: Dict[str, Any] = {k: _LIB_ENGINE_KW[k] for k in _ENGINE_SURFACED}
SMWST_KW: Dict[str, Any] = {"n_images": 16, "n_iterations": 60}
SWARM_KW: Dict[str, Any] = {
    "n_swarm": 20,
    "swarm_steps": 20,
    "equil_steps": 2000,
    # Initialization controls are projected from the library defaults so the resolved values enter the
    # pipeline fingerprint. Changing the safe seeding method must invalidate an older preparation.
    **{k: _LIB_SWARM_KW[k] for k in (
        "minimize_steps", "initialize_method", "steer_steps", "steer_stages",
        "seed_check_stride", "seed_max_spacing_fraction",
    )},
}
# sample_stride feeds MBAR; record_stride writes TS/committor structures; energy_stride is separate because
# an OpenMM energy read evaluates the PythonForce MLIP again.
FES_KW: Dict[str, Any] = {"window_force": 60.0, "window_force_by_index": None,
                          "convergence_blocks": 4,
                          "window_steps": 200000, "window_equil_steps": 20000,
                          "n_bins_s": 50, "record_stride": 10, "sample_stride": None,
                          "energy_stride": 0, "mbar_device": "auto",
                          **{k: _LIB_FES_KW[k] for k in (
                              "decorrelate", "min_effective_samples", "min_neighbor_overlap",
                              "require_internal_maximum",
                          )}}
# committor (the `ts` command): shoot unbiased trajectories from the TS, classify into the R / P basins.
COMMITTOR_KW: Dict[str, Any] = {"n_shots": 100, "max_steps": 5000, "check_every": 1, "n_shot_points": 50,
                                "max_time_ps": None, "selection_width": 0.05, "seed": 90001,
                                "source": "auto",
                                "basin_R": None, "basin_P": None,
                                # optional [{basin_R, basin_P}, ...], one per extracted TS in order: a
                                # multi-step reaction needs ADJACENT basins (TS1: R<->I, TS2: I<->P), not
                                # one global R/P pair applied to every transition state.
                                "basins": None,
                                # optional explicit path to a TS structure to validate (overrides the
                                # auto-located ts.rst7 / ts_*.rst7); relative to the config dir
                                "ts": None}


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
