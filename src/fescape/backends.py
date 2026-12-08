"""Lazy ASE energy/force calculator factories for MACE, UMA, conservative ORB and gpu4pyscf DFT.

The MD engine selects the physical MM, ML, ML/MM, QM or QM/MM Hamiltonian independently.
Charge and spin multiplicity are supplied through ASE atoms.info by the force
adapter. Model precision and OpenMM integration precision are separate settings.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

# ``mm`` = pure MM (no ML potential): run the box entirely at the MM (AMBER) level, for a system too large
# for an ML region or a purely conformational free energy. The MM topology is fixed, so an ``mm`` run
# cannot make or break a bond — it samples/reweights along the CVs at MM level only.
# ``dft`` = gpu4pyscf DFT (fescape.qm) in place of an MLIP: QM-only with engine.mode ml, QM/MM with mlmm.
VALID_MLIPS = ("mace", "uma", "orb", "dft", "mm")

# Backend default model — aligned with pdb2reaction.
DEFAULT_MODEL: Dict[str, str] = {
    "mace": "MACE-OMOL-0",
    "uma": "uma-s-1p2",
    "orb": "orb_v3_conservative_omol",
    "dft": "wb97m-v/def2-svp",  # functional/basis; = fescape.qm.DEFAULT_FUNC_BASIS (pdb2reaction's DFT default)
}

# The one released checkpoint UMA Nitro serves (fairchem.core.units.mlip_unit.api.inference.NITRO_CHECKPOINT).
UMA_NITRO_MODEL = "uma-s-1p2p1"

# Backend default MLIP precision (resolved from the ``"auto"`` token). fescape runs pure MD, not a
# finite-difference Hessian (the reason pdb2reaction defaults MACE/ORB to fp64), and fp32 is ~1.6x (MACE) /
# ~2.3x (ORB) faster with negligible force error — so every backend defaults to fp32. fp32 maps per backend:
# MACE default_dtype float32, ORB float32-high (TF32), UMA fp32. Opt back into fp64 with engine.precision: fp64.
# gpu4pyscf DFT always runs in double precision.
DEFAULT_PRECISION: Dict[str, str] = {"mace": "fp32", "uma": "fp32", "orb": "fp32", "dft": "fp64"}

# ORB expects orb_models' matmul-precision strings; bare "float32" silently demotes to the slow "highest"
# mode, so map fp32 -> "float32-high" (mirrors pdb2reaction.backends.orb._PRECISION_ALIASES).
_ORB_PRECISION: Dict[str, str] = {"fp32": "float32-high", "fp64": "float64"}

# Deprecated Orb model aliases (mirror pdb2reaction.backends.orb.ORB_DEPRECATED_MODEL_ALIASES).
_ORB_DEPRECATED_ALIASES: Dict[str, str] = {
    "orb-v1": "orb-v2", "orb-d3-v1": "orb-d3-v2", "orb-d3-sm-v1": "orb-d3-sm-v2",
    "orb-d3-xs-v1": "orb-d3-xs-v2", "orb-v1-mptraj-only": "orb-mptraj-only-v2",
    "orb-mptraj-only-v1": "orb-mptraj-only-v2",
}


# --- resolution (pure, thin-import-safe) -------------------------------------------------------

def resolve_mlip(mlip: Optional[str]) -> str:
    """Canonical backend name. ``None`` -> 'uma' (the package default backend); 'none'/'mm-only' -> 'mm'."""
    m = str(mlip or "uma").lower()
    if m in ("none", "mm-only", "mmonly"):
        m = "mm"
    if m not in VALID_MLIPS:
        raise ValueError(f"unknown engine.mlip {mlip!r}; choose from {VALID_MLIPS}")
    return m


def resolve_mode(engine_cfg: Dict[str, Any]) -> str:
    """Resolve the physical Hamiltonian independently of the ML calculator."""
    mode = str(engine_cfg.get("mode", "auto")).lower()
    mlip = resolve_mlip(engine_cfg.get("mlip", "uma"))
    if mode == "auto":
        return "mm" if mlip == "mm" else "mlmm"
    if mode not in ("mm", "ml", "mlmm"):
        raise ValueError("engine.mode must be 'mm', 'ml', 'mlmm', or 'auto'")
    if mode != "mm" and mlip == "mm":
        raise ValueError(f"engine.mode={mode!r} requires an ML calculator")
    return mode


def resolve_rigid_water(engine_cfg: Dict[str, Any]) -> bool:
    """Resolve water constraints: flexible for ML/MM and ML, rigid for pure MM."""
    value = engine_cfg.get("rigid_water", "auto")
    if isinstance(value, bool):
        return value
    if value == "auto":
        return resolve_mode(engine_cfg) == "mm"
    raise ValueError("engine.rigid_water must be 'auto', true, or false")


def resolve_precision(mlip: Optional[str], precision: Optional[str]) -> str:
    """Resolve the MLIP model precision to 'fp32' | 'fp64'. ``'auto'`` (or ``None``) -> per-backend default."""
    m = resolve_mlip(mlip)
    p = str(precision or "auto").lower()
    if p == "auto":
        return DEFAULT_PRECISION.get(m, "fp32")
    if m == "dft" and p == "fp32":
        raise ValueError("engine.precision fp32 is not available for engine.mlip 'dft' (gpu4pyscf runs in fp64)")
    if p in ("fp32", "fp64"):
        return p
    raise ValueError(f"engine.precision must be 'auto' | 'fp32' | 'fp64', got {precision!r}")


def resolve_model(mlip: Optional[str], model: Optional[str]) -> Optional[str]:
    """Resolve the backend model name. Empty / ``None`` / ``'auto'`` -> the backend default."""
    m = resolve_mlip(mlip)
    if m == "mm":
        return None
    if model is None or str(model).strip() in ("", "auto"):
        return DEFAULT_MODEL[m]
    return str(model).strip()


def resolve_embedding(engine_cfg: Dict[str, Any]) -> str:
    """Resolve QM/MM coupling: 'mechanical' | 'electrostatic'.

    ``auto`` selects electrostatic embedding for gpu4pyscf DFT QM/MM (engine.mlip dft with mode mlmm)
    and mechanical embedding otherwise. Electrostatic embedding is available only for DFT QM/MM.
    """
    value = str(engine_cfg.get("embedding", "auto") or "auto").lower()
    mode = resolve_mode(engine_cfg)
    qmmm = mode == "mlmm" and resolve_mlip(engine_cfg.get("mlip", "uma")) == "dft"
    if value == "auto":
        return "electrostatic" if qmmm else "mechanical"
    if value not in ("mechanical", "electrostatic"):
        raise ValueError(f"engine.embedding must be 'auto', 'mechanical' or 'electrostatic', got {value!r}")
    if value == "electrostatic" and not qmmm:
        raise ValueError("engine.embedding electrostatic needs engine.mlip: dft with engine.mode: mlmm")
    return value


def resolve_md_precision(engine_cfg: Dict[str, Any]) -> str:
    """OpenMM *platform* precision ('double' | 'mixed' | 'single') — separate from the MLIP model precision.

    ``engine.md_precision: auto`` (the default) resolves to 'double' for an ML/MM run (mixed/single NaNs the
    ML/MM MD on both CUDA and OpenCL — the unconstrained ML H-stretches blow up) and to 'mixed' for a pure
    ``mm`` run (fast and light, the point of the MM-only mode on a huge system). Override with an explicit
    'double' / 'mixed' / 'single'.
    """
    mp = str(engine_cfg.get("md_precision", "auto") or "auto").lower()
    if mp in ("double", "mixed", "single"):
        return mp
    if mp == "auto":
        return "mixed" if resolve_mode(engine_cfg) == "mm" else "double"
    raise ValueError(f"engine.md_precision must be 'auto' | 'double' | 'mixed' | 'single', got {mp!r}")


def validate_engine(engine_cfg: Dict[str, Any]) -> None:
    """Fail early (at config load) on a bad mlip / precision / md_precision, before any GPU/MD work."""
    resolve_mlip(engine_cfg.get("mlip", "uma"))
    resolve_precision(engine_cfg.get("mlip", "uma"), engine_cfg.get("precision"))
    resolve_md_precision(engine_cfg)
    mode = resolve_mode(engine_cfg)
    rigid_water = resolve_rigid_water(engine_cfg)
    constraints = engine_cfg.get("constraints", "None")
    if constraints not in (None, "None", "HBonds", "AllBonds"):
        raise ValueError("engine.constraints must be None, HBonds, or AllBonds")
    if mode == "mlmm" and (rigid_water or constraints not in (None, "None")):
        import warnings
        warnings.warn(
            "Explicit water or bond constraints in ML/MM override the flexible water and "
            "constraint-free defaults. MM-region water can remain rigid; constraints touching "
            "the ML region are checked at build time.", stacklevel=2)
    if engine_cfg.get("ensemble", "nvt") not in ("nvt", "npt"):
        raise ValueError("engine.ensemble must be 'nvt' or 'npt'")
    if not isinstance(engine_cfg.get("ml_long_range", False), bool):
        raise ValueError("engine.ml_long_range must be true or false")
    if engine_cfg.get("link_mode", "fixed") not in ("fixed", "scaled"):
        raise ValueError("engine.link_mode must be 'fixed' or 'scaled' (oniom/qmmm link placement)")
    import math
    for key, default in (("timestep_fs", 0.5), ("pressure_bar", 1.0), ("friction_per_ps", 1.0)):
        value = engine_cfg.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"engine.{key} must be positive and finite")
    interval = engine_cfg.get("barostat_interval", 25)
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        raise ValueError("engine.barostat_interval must be a positive integer")
    m = engine_cfg.get("method", "oniom")
    if m not in ("oniom", "qmmm"):
        raise ValueError(f"unknown engine.method {m!r}; use 'oniom' (subtractive, default) or 'qmmm' (additive)")
    if mode == "mlmm" and m == "oniom" and engine_cfg.get("ml_long_range", False):
        raise ValueError("engine.method: oniom requires ml_long_range: false (isolated ML model)")
    if resolve_embedding(engine_cfg) == "electrostatic" and engine_cfg.get("ml_long_range", False):
        raise ValueError("engine.embedding electrostatic requires ml_long_range: false")
    compile_mlip = engine_cfg.get("mlip_compile", False)
    if not isinstance(compile_mlip, bool):
        raise ValueError(f"engine.mlip_compile must be true or false, got {compile_mlip!r}")
    mlip = resolve_mlip(engine_cfg.get("mlip", "uma"))
    cueq = engine_cfg.get("mace_cueq", "auto")
    if cueq != "auto" and not isinstance(cueq, bool):
        raise ValueError(f"engine.mace_cueq must be 'auto', true or false, got {cueq!r}")
    if cueq is True and mlip != "mace":
        raise ValueError("engine.mace_cueq: true applies only to engine.mlip: mace")
    nitro = engine_cfg.get("uma_nitro", False)
    if not isinstance(nitro, bool):
        raise ValueError(f"engine.uma_nitro must be true or false, got {nitro!r}")
    if nitro:
        model = resolve_model(mlip, engine_cfg.get("ml_model")) if mlip == "uma" else None
        if mlip != "uma" or (model != UMA_NITRO_MODEL and not os.path.isfile(str(model))):
            raise ValueError(f"engine.uma_nitro: true needs engine.mlip: uma with ml_model {UMA_NITRO_MODEL} "
                             "(or a fine-tuned checkpoint of it)")
        if resolve_precision(mlip, engine_cfg.get("precision")) != "fp32":
            raise ValueError("engine.uma_nitro runs TF32 kernels and needs engine.precision fp32/auto")
    if mlip in ("mm", "dft") and compile_mlip:
        raise ValueError(f"engine.mlip_compile=true is invalid for engine.mlip={mlip!r} (there is no MLIP)")
    if mlip == "dft":
        from .qm import resolve_dft_options, split_func_basis
        split_func_basis(resolve_model(mlip, engine_cfg.get("ml_model")))
        if resolve_dft_options(engine_cfg.get("dft"))["solvent"] and mode != "ml":
            raise ValueError("engine.dft.solvent (implicit solvent) applies only to QM-only dynamics "
                             "(engine.mode: ml); QM/MM has explicit MM solvent")
        if str(engine_cfg.get("device", "auto")).lower() == "cpu":
            raise ValueError("engine.mlip 'dft' runs gpu4pyscf and needs engine.device 'auto' or 'cuda'")
    elif engine_cfg.get("dft") is not None:
        raise ValueError("engine.dft applies only to engine.mlip: dft")


# --- ASE calculator factory (heavy imports local) ----------------------------------------------

def build_ase_calculator(mlip: str, *, model: Optional[str] = None, precision: str = "auto",
                         device: str = "auto", task: str = "omol", mlip_compile: bool = False,
                         dft: Optional[Dict[str, Any]] = None, mace_cueq="auto", uma_nitro: bool = False):
    """Return an energy+forces ASE calculator for the ML backend.

    Charge / spin are NOT passed here: fescape's ML PythonForce (fescape.mlmm.build_ml_force) writes them
    onto the per-step ``atoms.info``, and each calculator (MACE-OMOL, ORB, fairchem UMA) reads
    ``atoms.info['charge'] / ['spin']`` at evaluation time. ``dft`` holds the engine.dft options of
    the gpu4pyscf calculator (``model`` is then 'functional/basis').
    """
    m = resolve_mlip(mlip)
    if m == "mm":
        raise ValueError("engine.mlip='mm' is a pure-MM run and has no ML calculator")
    prec = resolve_precision(m, precision)
    mdl = resolve_model(m, model)
    assert mdl is not None  # resolve_model only returns None for 'mm', excluded above
    if m == "mace":
        return _build_mace(mdl, prec, device, mlip_compile, mace_cueq)
    if m == "uma":
        return _build_uma(mdl, prec, device, task, mlip_compile, uma_nitro)
    if m == "orb":
        return _build_orb(mdl, prec, device, mlip_compile)
    if m == "dft":
        from .qm import build_dft_calculator
        return build_dft_calculator(mdl, dft, device)
    raise ValueError(f"unknown mlip {mlip!r}")  # pragma: no cover


def _resolve_device(device: str) -> str:
    import torch
    dev = str(device).lower()
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda") and torch.cuda.is_available():
        _warn_if_gpu_newer_than_torch(torch)
    return dev


def _warn_if_gpu_newer_than_torch(torch) -> None:
    """Warn (don't fail) if the GPU's compute capability is newer than anything this torch build targets —
    the 'no kernel image is available for execution on the device' case (e.g. a Blackwell sm_120 card under a
    torch built only up to sm_90)."""
    try:
        major, minor = torch.cuda.get_device_capability()
        caps = [int(a.split("_")[-1]) for a in torch.cuda.get_arch_list() if a.split("_")[-1].isdigit()]
    except (RuntimeError, AttributeError, ValueError, IndexError):
        return  # a diagnostic preflight must never block the run; skip the check if the torch query errors
    if caps and (major * 10 + minor) > max(caps):
        import warnings
        warnings.warn(
            f"GPU compute capability sm_{major}{minor} is newer than this torch build "
            f"({torch.__version__}, targets {torch.cuda.get_arch_list()}); the MLIP forward may fail with "
            f"'no kernel image is available'. Install a torch build that includes sm_{major}{minor} "
            f"(e.g. a cu129 build for Blackwell sm_120), or run on a matching GPU.",
            stacklevel=3)


# MACE --------------------------------------------------------------------------------------------

_MACE_OFF_SIZES = ("small", "medium", "large")


def _mace_off_size_or_none(spec_l: str):
    """The MACE-OFF size for an off spec, or None when this is not a (valid-size) MACE-OFF alias.

    Returning None (rather than defaulting to 'small') keeps a bare local filename like
    'mace-off-finetuned.pt' from silently loading foundation MACE-OFF-small — it falls through to the
    file / MACE-MP resolution instead.
    """
    if spec_l.startswith("off:"):
        size = spec_l.split(":", 1)[1].strip()
        return size if size in _MACE_OFF_SIZES else None
    if spec_l.startswith("off-") or spec_l.startswith("mace-off"):
        return next((s for s in _MACE_OFF_SIZES if spec_l.endswith(s)), None)
    return None


def resolve_mace_cueq(value, device: str) -> bool:
    """Use cuEquivariance for MACE: ``auto`` = on for a CUDA device with cuequivariance-torch and its CUDA ops."""
    if isinstance(value, bool):
        return value
    if not str(device).startswith("cuda"):
        return False
    import importlib.util
    return all(importlib.util.find_spec(name) is not None
               for name in ("cuequivariance_torch", "cuequivariance_ops_torch"))


def _build_mace(model: str, precision: str, device: str, mlip_compile: bool = False, cueq="auto"):
    """MACE via mace.calculators: MACE-OMOL (default) / MACE-OFF / MACE-MP / local .model or URL."""
    default_dtype = "float64" if precision == "fp64" else "float32"
    dev = _resolve_device(device)
    try:
        from mace.calculators import mace_mp, mace_off, mace_omol
    except Exception as exc:  # pragma: no cover - exercised only with the heavy env
        raise ImportError(
            "MACE backend needs mace-torch (>=0.3.17): `pip install mace-torch`. Missing: " + str(exc)
        ) from exc

    spec = str(model).strip()
    spec_l = spec.lower()
    # MD needs energy and forces only; cuEquivariance replaces e3nn kernels for the same model (MACE turns
    # torch compilation off when it is on).
    compile_kw = {"compile_mode": "default"} if mlip_compile else {}
    compile_kw.update(enable_cueq=resolve_mace_cueq(cueq, dev), compute_stress=False)

    # Local file / URL FIRST — a local checkpoint may be named 'off-...'/'mace-off...'; it must load as a
    # file, not be shadowed by the MACE-OFF alias guard below.
    if os.path.exists(spec) or spec.startswith(("http://", "https://")):
        from mace.calculators.mace import MACECalculator
        return MACECalculator(model_paths=spec, device=dev, default_dtype=default_dtype, **compile_kw)

    # MACE-OMOL (OMol25; charge/spin conditioned) — the default. "MACE-OMOL-0" -> the extra_large checkpoint.
    if spec_l.startswith("omol:") or spec_l in (
        "mace-omol-0", "mace_omol_0", "maceomol0", "omol-extra_large", "extra_large",
    ):
        alias = spec.split(":", 1)[1].strip().lower() if spec_l.startswith("omol:") else ""
        if alias in ("", "mace-omol-0", "mace_omol_0", "maceomol0"):
            alias = "extra_large"
        return mace_omol(model=alias, device=dev, default_dtype=default_dtype, **compile_kw)

    # MACE-OFF (neutral organic) — 'off:<size>' or an explicit alias ending in a size ('off-small',
    # 'mace-off23-large', ...). A non-size 'off-'/'mace-off' spec is NOT treated as MACE-OFF.
    off_size = _mace_off_size_or_none(spec_l)
    if off_size is not None:
        return mace_off(model=off_size, device=dev, default_dtype=default_dtype, **compile_kw)

    # MACE-MP (materials) — "mp:medium" or a bare alias like "medium".
    if spec_l.startswith("mp:"):
        alias = spec.split(":", 1)[1].strip() or None
        return mace_mp(model=alias, device=dev, default_dtype=default_dtype, **compile_kw)

    # Fall back to MACE-MP alias resolution (e.g. "medium-omat-0"); raises inside mace_mp if unknown.
    return mace_mp(model=spec, device=dev, default_dtype=default_dtype, **compile_kw)


# UMA (fairchem) ----------------------------------------------------------------------------------

def _build_uma(model: str, precision: str, device: str, task: str, mlip_compile: bool = False,
               nitro: bool = False):
    """UMA via fairchem FAIRChemCalculator (an ASE calculator). fp64 uses InferenceSettings(float64)."""
    try:
        from fairchem.core import pretrained_mlip, FAIRChemCalculator
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "UMA backend needs fairchem-core (>=2.26.0) plus a HuggingFace token for the UMA weights: "
            "`pip install fairchem-core`. Missing: " + str(exc)
        ) from exc

    dev = _resolve_device(device)
    kwargs: Dict[str, Any] = {"device": dev}
    # Named upstream presets change between releases (fairchem 2.24+ defaults to TF32 Nitro). Pass every
    # setting explicitly: fairchem's full-FP32 fast path (merged MoLE experts, no activation checkpointing)
    # with the requested precision and compilation. MoLE merging assumes a fixed composition, charge and
    # spin, as in MD; fairchem falls back to the unmerged model if they change. Nitro is opt-in TF32.
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
    kwargs["inference_settings"] = InferenceSettings(
        compile=mlip_compile, base_precision_dtype="float64" if precision == "fp64" else "float32",
        tf32=nitro, activation_checkpointing=False, merge_mole=True, nitro=nitro)
    predictor = pretrained_mlip.get_predict_unit(str(model), **kwargs)
    return FAIRChemCalculator(predictor, task_name=str(task))


# ORB (orb-models) --------------------------------------------------------------------------------

def _is_conservative_orb(model_name: str) -> bool:
    norm = str(model_name).replace("_", "-").lower()
    return ("conservative" in norm) and ("direct" not in norm)


def _resolve_orb_loader(orb_pretrained, model_name: str):
    norm_dash = str(model_name).replace("_", "-").lower()
    if norm_dash in _ORB_DEPRECATED_ALIASES:
        model_name = _ORB_DEPRECATED_ALIASES[norm_dash]
    if not _is_conservative_orb(model_name):
        raise ValueError(
            f"only conservative (energy-conserving) Orb models are supported for MD; got {model_name!r}"
        )
    if hasattr(orb_pretrained, "ORB_PRETRAINED_MODELS"):
        model_map = getattr(orb_pretrained, "ORB_PRETRAINED_MODELS")
        cands = [model_name, model_name.replace("_", "-"), model_name.replace("-", "_")]
        cands += [c.lower() for c in cands]
        for cand in cands:
            if cand in model_map:
                return model_map[cand]
        lower_map = {str(k).lower(): v for k, v in model_map.items()}
        for cand in cands:
            if str(cand).lower() in lower_map:
                return lower_map[str(cand).lower()]
    for cand in (model_name, model_name.replace("-", "_"), model_name.lower().replace("-", "_")):
        if hasattr(orb_pretrained, cand):
            return getattr(orb_pretrained, cand)
    raise ValueError(f"unknown Orb model {model_name!r}")


def _build_orb(model: str, precision: str, device: str, mlip_compile: bool = False):
    """ORB via orb-models: load a conservative Orb model and return its ASE calculator (energy+forces)."""
    try:
        from orb_models.forcefield import pretrained as orb_pretrained
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "ORB backend needs orb-models: `pip install orb-models`. Missing: " + str(exc)
        ) from exc

    dev = _resolve_device(device)
    prec = _ORB_PRECISION[precision]
    if not _is_conservative_orb(model):
        raise ValueError(
            f"only conservative (energy-conserving) Orb models are supported for MD; got {model!r}"
        )
    loader = _resolve_orb_loader(orb_pretrained, str(model))

    # Never discard a requested compile flag: a compile failure must be visible to the benchmark/run.
    try:
        out = loader(device=dev, precision=prec, compile=mlip_compile)
    except Exception as exc:  # pragma: no cover
        raise ImportError(f"failed to load Orb model {model!r}: {exc}") from exc
    if isinstance(out, tuple) and len(out) >= 2:
        model_obj, adapter = out[0], out[1]
    else:
        model_obj, adapter = out, None

    def _try(cls):
        combos = []
        if adapter is not None:
            combos += [((model_obj, adapter), {"device": dev}), ((model_obj, adapter), {})]
        combos += [((model_obj,), {"device": dev}), ((model_obj,), {})]
        for args, kw in combos:
            try:
                return cls(*args, **kw)
            except TypeError:
                continue
        return None

    for mod in ("orb_models.forcefield.inference.calculator", "orb_models.forcefield.calculator"):
        try:
            import importlib
            ORBCalculator = getattr(importlib.import_module(mod), "ORBCalculator")
        except Exception:
            continue
        calc = _try(ORBCalculator)
        if calc is not None:
            return calc
    raise ImportError("failed to build ORBCalculator from orb-models")  # pragma: no cover
