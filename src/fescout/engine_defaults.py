"""Single source of truth for the ML/MM engine + SMwST/swarm/FES default parameter dictionaries.

Every default lives here once and is merged with the YAML config and explicit overrides
(defaults < YAML < CLI).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

# --- String method with swarms of trajectories -------------------------------------------------
SMWST_KW: Dict[str, Any] = {
    "n_images": 20,          # M: number of string images (incl. the two fixed end points)
    "n_iterations": 100,     # max SMwST iterations
    "fix_endpoints": True,    # hold the reactant/product images at their initial CV values
    "update_perp_only": True,  # move images by the perpendicular drift only (tangential = reparam's job);
                               # the canonical finite-T string update, prevents images sliding off-path
    "smooth_param": 0.1,      # a in z' = (a/2) z_{i-1} + (1-a) z_i + (a/2) z_{i+1}
    "reparametrize": True,    # redistribute images to equal arc length each iteration
    "converge_rms_cv": 0.02,  # convergence: RMS image displacement in CV units (Å / rad) per iteration
    "converge_patience": 3,   # require this many consecutive iterations below the threshold
    "checkpoint_every": 1,    # save string_iter_XXX.npy every N iterations
    "seed": 20240601,         # base RNG seed (per-swarm seeds derive from this + indices)
}

# --- Swarm of trajectories ---------------------------------------------------------------------
SWARM_KW: Dict[str, Any] = {
    "n_swarm": 20,           # trajectories launched per image per iteration
    "swarm_steps": 10,       # unbiased MD steps per swarm trajectory (~20 fs at 2 fs)
    "equil_steps": 1000,     # restrained equilibration steps per image per iteration (~2 ps at 2 fs)
    "drift_clip": None,      # optional max |drift| per CV (Å/rad) to reject blown-up swarms; None = off
    "minimize_steps": 0,     # initial energy-minimize before the chained string equilibration; 0 => engine default
}

# --- MD engine (OpenMM NNP/MM) -----------------------------------------------------------------
ENGINE_KW: Dict[str, Any] = {
    "backend": "openmm",
    "mlip": "uma",
    "method": "oniom",     # "oniom" (subtractive, default) | "qmmm" (additive mechanical embedding)          # "mace" | "uma" | "orb" | "mm"  (mm = pure MM, no ML potential; the ML backends
                             # all run through fescout's own per-step PythonForce — see fescout.mlmm)
    "ml_model": None,        # backend model name; None => backend default (MACE-OMOL-0 / uma-s-1p2 /
                             # orb_v3_conservative_omol). See fescout.backends.DEFAULT_MODEL.
    "charge": "auto",        # ML-region TOTAL charge. "auto" derives the integer charge from the
                             # region's residue formal charges (correct for a charged ligand/residue);
                             # an explicit int overrides. Leaving it 0 on a charged region silently ran
                             # the charge-conditioned MLIP on the wrong electronic state.
    "spin": 1,               # ML-region spin multiplicity (via atoms.info)
    "task": "omol",          # UMA task head
    "precision": "auto",     # MLIP MODEL precision: "auto" | "fp32" | "fp64". auto => fp32 for all backends
                             # (fescout runs MD, not a Hessian; ~1.6-2.3x faster — fescout.backends.DEFAULT_PRECISION).
    "md_precision": "auto",  # OpenMM PLATFORM precision: "auto" | "double" | "mixed" | "single". auto =>
                             # double for ML/MM (mixed/single NaNs the ML/MM MD), mixed for a pure mm run.
    "device": "auto",        # "auto" | "cuda" | "cpu" (MLIP torch device)
    "platform": "auto",      # OpenMM platform: "auto" (CUDA->OpenCL->CPU) | "CUDA" | "OpenCL" | "CPU".
                             # auto falls back to OpenCL at Context creation when the CUDA driver is older
                             # than the conda CUDA toolkit (CUDA_ERROR_UNSUPPORTED_PTX_VERSION); set
                             # "OpenCL" explicitly (with precision fp64) on such GPUs (e.g. an RTX 3090
                             # whose CUDA driver predates the conda CUDA toolkit).
    "timestep_fs": 0.5,      # ML/MM MD default = 0.5 fs, because NOTHING is constrained (see `constraints`
                             # and `rigid_water` below): the fastest motion in the box is a free X-H stretch
                             # (~3000-3700 cm^-1, ~9-11 fs period). Raise to 1 fs only after an energy-drift
                             # test on the actual system; 2 fs NaNs an unconstrained box.
    "temperature_K": 300.0,
    "friction_per_ps": 1.0,  # LangevinMiddle friction
    "nonbonded_cutoff_nm": 1.0,  # PME real-space cutoff. ML/MM MD is ALWAYS a periodic PME box (no cluster/droplet).
    "constraints": "None",   # OpenMM constraint preset. "None" is the ONLY correct value for an ML/MM run:
                             # a holonomic constraint is a per-step geometric PROJECTION, not an energy term,
                             # so a constrained X-H inside the ML region can never break no matter what the
                             # MLIP (or a restraint of any force constant) says. The default `method: oniom`
                             # uses the full MM system unchanged, so such constraints survive into production.
                             # createSystem also DROPS the matching HarmonicBondForce term for every bond it
                             # constrains, while E_MM^model is built unconstrained -> the ONIOM subtraction
                             # stops matching. Mirrors mlmm_toolkit (MLMMCalculator / hessian_ff).
    "rigid_water": True,     # SETTLE on BULK solvent only. OPC/TIP3P/TIP4P are parameterized AS rigid
                             # models, so flexing them under the prmtop's incidental bond/angle terms gives
                             # an unvalidated water model and moves the 4-point virtual site. Any water that
                             # is INSIDE ml_region is freed automatically at build time (the MLIP must own
                             # it) — this flag governs the MM-region water only.
    "minimize_steps": 200,
}

# --- Free energy estimation --------------------------------------------------------------------
FES_KW: Dict[str, Any] = {
    "estimator": "mbar",     # "mbar" (umbrella along string) | "meanforce" (TI along string)
    "window_force": 20.0,    # umbrella force constant (kcal/mol/Å^2 for distance CVs)
    "window_steps": 100000,  # production steps per umbrella window (~0.2 ns at 2 fs)
    "window_steps_by_index": None,  # optional {index: steps} override, so a barrier region can be sampled
                                    # longer than a flat basin without lengthening every window
    "window_equil_steps": 10000,
    "pcv_lambda": None,      # path-CV smoothing lambda; None => auto = 1/(mean inter-image dist)^2
    "n_bins_s": 50,          # bins along the path progress coordinate s in [0,1]
    "temperature_K": 300.0,
    "record_stride": 0,      # if >0 (and a recorder is supplied), record energy+CV+coords every N steps
    "mbar_device": "auto",   # MBAR (pymbar/JAX) solve device: "auto"/"gpu" run on the GPU (fast), "cpu" forces
                             # the CPU. GPU runs WITHOUT XLA's default ~75%-VRAM preallocation, so it coexists
                             # with the resident MLIP instead of OOM-ing at the end of a run.
    # --- per-window parallelism (production sampling only; MM prep + chained init stay serial) ---
    "max_workers": 1,        # concurrent window-worker SUBPROCESSES in THIS job. 1 = the serial in-process
                             # loop (default; unchanged). >1 fans the independent windows out over GPUs.
                             # A subprocess per window (not fork/threads): CUDA is already initialized in the
                             # parent after the chained init, and forking a live CUDA context is unsafe.
    "max_workers_per_node": None,  # GPUs to round-robin over on this node; None => auto-detect from
                                   # CUDA_VISIBLE_DEVICES / nvidia-smi. Workers are pinned one-per-GPU
                                   # (worker k -> gpu k % max_workers_per_node) so max_workers should not
                                   # exceed the node's GPU count for a single-node job.
    "gpu_ids": None,         # explicit GPU id list to use (overrides detection), e.g. [0, 1, 2, 3].
}


def merged(base: Dict[str, Any], *overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return ``base`` updated by each non-None override dict (shallow)."""
    out = dict(base)
    for ov in overrides:
        if not ov:
            continue
        for k, v in ov.items():
            if v is not None:
                out[k] = v
    return out
