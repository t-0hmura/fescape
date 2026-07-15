"""Single source of truth for fescout defaults (mdflow-style). Merged with system.yaml.

fescout owns the MM-prep blocks (md.*) + orchestration; the engine/smwst/swarm/fes blocks are passed
straight through to the swarmfes library.
"""
from __future__ import annotations

from typing import Any, Dict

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
    "restraint_mask": "protein_heavy",  # which atoms get the equilibration positional restraint
}

# Passed verbatim to swarmfes (see swarmfes.defaults). fescout only sets sensible pipeline defaults.
ENGINE_KW: Dict[str, Any] = {"mlip": "mace", "precision": "fp64", "platform": "auto",
                             "timestep_fs": 1.0, "temperature_K": 300.0}
SMWST_KW: Dict[str, Any] = {"n_images": 16, "n_iterations": 60}
SWARM_KW: Dict[str, Any] = {"n_swarm": 20, "swarm_steps": 20, "equil_steps": 2000}
# record_stride: energy + structure are recorded every N production steps (string & umbrella), feeding
# TS extraction and the committor shooting ensemble.
FES_KW: Dict[str, Any] = {"window_force": 60.0, "window_steps": 200000, "window_equil_steps": 20000,
                          "n_bins_s": 50, "record_stride": 10}
# committor (the `ts` command): shoot unbiased trajectories from the TS, classify into the R / P basins.
COMMITTOR_KW: Dict[str, Any] = {"n_shots": 100, "max_steps": 5000, "check_every": 50, "n_shot_points": 1,
                                "basin_R": None, "basin_P": None}
HPC_KW: Dict[str, Any] = {"site": "local", "jobname": "fescout"}


def deep_merge(base: dict, override: dict | None) -> dict:
    """Recursively merge override into a copy of base (override wins; dicts merged)."""
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out
