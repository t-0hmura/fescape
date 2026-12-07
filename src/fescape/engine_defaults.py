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
    "equil_steps": 1000,     # restrained steps per starting configuration (~2 ps at 2 fs)
    "drift_clip": None,      # optional max |drift| per CV (Å/rad) to reject blown-up swarms; None = off
    "minimize_steps": 0,     # initial energy-minimize before the chained string equilibration; 0 => engine default
    # Window/string seeds must not be created by minimizing directly at a barrier top: the 0 K optimizer
    # falls into either basin. Move the restraint center gradually under finite-temperature dynamics, then
    # equilibrate at the final center. ``minimize`` retains the historical path as an explicit opt-in.
    "initialize_method": "steered_md",  # "steered_md" | "minimize"
    "steer_steps": 2000,     # total restrained MD steps while moving from the current CV to the next center
    "steer_stages": 20,      # piecewise-linear target updates during those steps
    "seed_check_stride": 50, # average CV placement over final restrained equilibration at this cadence
    # Fixed-path umbrella preparation rejects a seed that lands more than this fraction of its local
    # neighbor spacing from its requested center. <=0 or None disables the gate for controlled legacy use.
    "seed_max_spacing_fraction": 0.5,
}

# --- MD engine (OpenMM NNP/MM) -----------------------------------------------------------------
ENGINE_KW: Dict[str, Any] = {
    "backend": "openmm",
    "mode": "auto",         # mm | ml | mlmm; auto selects mm for mlip:mm, otherwise mlmm
    "ensemble": "nvt",      # nvt | npt; applies to production MD and biased sampling
    "pressure_bar": 1.0,
    "barostat_interval": 25,
    "ml_long_range": False, # qmmm: whether the ML model itself includes Ewald/PME electrostatics
    "link_mode": "fixed",   # oniom/qmmm: fixed ML-H length | scaled ML-MM displacement
    "mlip": "uma",          # "mace" | "uma" | "orb" | "dft" | "mm" (pure MM, no ML potential); ML backends
                            # run through fescape's per-step PythonForce — see fescape.mlmm. "dft" runs
                            # gpu4pyscf DFT (fescape.qm): QM-only with mode ml, QM/MM with mode mlmm.
    "method": "oniom",     # oniom: retain all boundary MM terms; qmmm: upstream cap-based removal
    "embedding": "auto",    # auto | mechanical | electrostatic. auto: electrostatic for mlip dft with mode
                            # mlmm (gpu4pyscf Ewald QM/MM), mechanical otherwise (the only MLIP embedding).
                            # gpu4pyscf options live in an optional engine.dft mapping (fescape.qm.DFT_KW).
    "ml_model": None,        # backend model name; None => backend default (MACE-OMOL-0 / uma-s-1p2 /
                             # orb_v3_conservative_omol / wb97m-v/def2-svp). See fescape.backends.DEFAULT_MODEL.
    "charge": "auto",        # ML-region TOTAL charge. "auto" derives the integer charge from the
                             # region's residue formal charges (correct for a charged ligand/residue);
                             # an explicit int overrides. Leaving it 0 on a charged region silently ran
                             # the charge-conditioned MLIP on the wrong electronic state.
    "spin": 1,               # ML-region spin multiplicity (via atoms.info)
    "task": "omol",          # UMA task head
    "precision": "auto",     # MLIP MODEL precision: "auto" | "fp32" | "fp64". auto => fp32 for all backends
                             # (fescape runs MD, not a Hessian; ~1.6-2.3x faster — fescape.backends.DEFAULT_PRECISION).
    "mlip_compile": False,   # opt in to the backend's supported torch compilation path. Keep off until a
                             # representative GPU benchmark proves warm-step speedup after cold compile cost.
    "mace_cueq": "auto",     # MACE cuEquivariance kernels: auto (on for CUDA when cuequivariance-torch and
                             # its CUDA ops are installed) | true | false. Same model, fused GPU kernels.
    "uma_nitro": False,      # UMA Nitro (fairchem >=2.24): fused TF32 kernels for uma-s-1p2p1 only. Reduced
                             # precision, so opt-in; the default UMA path stays full FP32.
    "md_precision": "auto",  # OpenMM PLATFORM precision: "auto" | "double" | "mixed" | "single". auto =>
                             # double for ML/MM (mixed/single NaNs the ML/MM MD), mixed for a pure mm run.
    "device": "auto",        # "auto" | "cuda" | "cpu" (MLIP torch device)
    "platform": "auto",      # OpenMM platform: "auto" (CUDA->OpenCL->CPU) | "CUDA" | "OpenCL" | "CPU".
                             # auto falls back to OpenCL at Context creation when the CUDA driver is older
                             # than the installed CUDA runtime (CUDA_ERROR_UNSUPPORTED_PTX_VERSION); set
                             # "OpenCL" explicitly (with precision fp64) on such GPUs (e.g. an RTX 3090
                             # whose CUDA driver predates the openmm[cuda13] wheels).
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
                             # MLIP (or a restraint of any force constant) says. createSystem also DROPS the
                             # matching HarmonicBondForce term for every constrained bond, so constraints must
                             # be rejected before the symbolic model-MM cancellation. Mirrors mlmm_toolkit
                             # (MLMMCalculator / hessian_ff).
    "rigid_water": "auto",   # auto: fully flexible water for ML/MM and ML, rigid water for pure MM.
                             # Explicit booleans override this choice; see README configuration notes.
    "minimize_steps": 200,
}

# --- Free energy estimation --------------------------------------------------------------------
FES_KW: Dict[str, Any] = {
    "estimator": "mbar",     # "mbar" (umbrella along string) | "meanforce" (TI along string)
    "window_force": 20.0,    # umbrella force constant (kcal/mol/Å^2 for distance CVs)
    "window_force_by_index": None,  # {window: scalar or one value per CV}; overrides window_force
    "window_steps": 100000,  # production steps per umbrella window (~0.2 ns at 2 fs)
    "window_steps_by_index": None,  # optional {index: steps} override, so a barrier region can be sampled
                                    # longer than a flat basin without lengthening every window
    "window_equil_steps": 10000,
    "pcv_lambda": None,      # path-CV smoothing lambda; None => auto = 1/(mean inter-image dist)^2
    "n_bins_s": 50,          # bins along the path progress coordinate s in [0,1]
    "convergence_blocks": 0,  # optional chronological PMF diagnostics; app default is four blocks
    "temperature_K": 300.0,
    "record_stride": 0,      # if >0 (and a recorder is supplied), record CV+coords every N steps
    "sample_stride": None,   # MBAR CV sampling interval; None keeps the legacy ~2000 samples/window policy
    "energy_stride": 0,      # energy readback triggers another PythonForce/MLIP evaluation; 0 disables it
    "mbar_device": "auto",   # MBAR (pymbar/JAX) solve device: "auto"/"cpu" use the robust CPU path;
                             # "gpu" is explicit opt-in. GPU runs without XLA's default ~75%-VRAM
                             # preallocation so it can coexist with a resident MLIP.
    "decorrelate": True,     # detect the equilibrated production region from the restraint-energy series,
                             # then subsample correlated frames before MBAR (required for valid uncertainty)
    "min_effective_samples": 50,  # minimum decorrelated samples retained in every window
    "min_neighbor_overlap": 0.03, # minimum in BOTH first off-diagonals of the MBAR overlap matrix
    "require_internal_maximum": True,  # each declared reaction segment must turn over before its endpoint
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
