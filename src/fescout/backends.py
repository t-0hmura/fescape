"""ML/MM backend factory for fescout — one energy+forces ASE calculator per backend.

Mirrors pdb2reaction's backend registry (fescout and pdb2reaction are independent repos; this duplication
is intentional). fescout runs the ML potential inside a periodic OpenMM box through its own per-step
``openmm.PythonForce`` (fescout.mlmm.build_ml_force) — it wraps any ASE calculator, sets the ML-region
positions and cell, calls ``get_potential_energy`` / ``get_forces`` and converts the units. So each backend
only needs to provide **energy + forces**; the Hessian / pysisyphus / freeze-atom machinery of the p2r
backends is a TS-path concern and is dropped here.

Backends (all OMol25-domain foundation MLIPs, so a charged active site is IN domain — unlike the
neutral-organic MACE-OFF, whose out-of-domain barriers on the -2 chorismate / +1 SAM systems were the
whole reason to switch):

    mace : mace-torch     MACE-OMOL / MACE-OFF / MACE-MP / local .model    default MACE-OMOL-0 , fp32
    uma  : fairchem-core  uma-s-1p2 / uma-s-1p1 / uma-m-1p1                 default uma-s-1p2   , fp32
    orb  : orb-models     orb_v3_conservative_omol (conservative only)     default that model  , fp32
    mm   : (pure MM, no ML potential — huge-system MD/FES along the CVs; no ML calculator)

The default MODEL mirrors ``pdb2reaction.backends`` (``DEFAULT_UMA_MODEL = uma-s-1p2``). The default
PRECISION does NOT: pdb2reaction defaults MACE/ORB to fp64 for its finite-difference Hessian, but fescout
runs pure MD (no Hessian), where fp32 runs the MLIP forward ~1.6x (MACE) to ~2.3x (ORB) faster with
negligible force error (measured on the CM ML region: MACE 0.002 %, ORB 0.045 % of the max force). So
fescout defaults every backend to fp32 (the ``"auto"`` token). The OpenMM integration stays double
(``engine.md_precision``, separate); pass ``engine.precision: fp64`` to opt back into fp64.

All heavy imports (torch / mace / fairchem / orb-models) are LOCAL to each builder, so this module imports
under the thin CI environment: the CPU test suite exercises the ``resolve_*`` logic without a GPU/ML stack.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

# ``mm`` = pure MM (no ML potential): run the box entirely at the MM (AMBER) level, for a system too large
# for an ML region or a purely conformational free energy. The MM topology is fixed, so an ``mm`` run
# cannot make or break a bond — it samples/reweights along the CVs at MM level only.
VALID_MLIPS = ("mace", "uma", "orb", "mm")

# Backend default model — aligned with pdb2reaction.
DEFAULT_MODEL: Dict[str, str] = {
    "mace": "MACE-OMOL-0",
    "uma": "uma-s-1p2",
    "orb": "orb_v3_conservative_omol",
}

# Backend default MLIP precision (resolved from the ``"auto"`` token). fescout runs pure MD, not a
# finite-difference Hessian (the reason pdb2reaction defaults MACE/ORB to fp64), and fp32 is ~1.6x (MACE) /
# ~2.3x (ORB) faster with negligible force error — so every backend defaults to fp32. fp32 maps per backend:
# MACE default_dtype float32, ORB float32-high (TF32), UMA fp32. Opt back into fp64 with engine.precision: fp64.
DEFAULT_PRECISION: Dict[str, str] = {"mace": "fp32", "uma": "fp32", "orb": "fp32"}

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


def resolve_precision(mlip: Optional[str], precision: Optional[str]) -> str:
    """Resolve the MLIP model precision to 'fp32' | 'fp64'. ``'auto'`` (or ``None``) -> per-backend default."""
    m = resolve_mlip(mlip)
    p = str(precision or "auto").lower()
    if p == "auto":
        return DEFAULT_PRECISION.get(m, "fp32")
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
        return "mixed" if resolve_mlip(engine_cfg.get("mlip", "uma")) == "mm" else "double"
    raise ValueError(f"engine.md_precision must be 'auto' | 'double' | 'mixed' | 'single', got {mp!r}")


def validate_engine(engine_cfg: Dict[str, Any]) -> None:
    """Fail early (at config load) on a bad mlip / precision / md_precision, before any GPU/MD work."""
    resolve_mlip(engine_cfg.get("mlip", "uma"))
    resolve_precision(engine_cfg.get("mlip", "uma"), engine_cfg.get("precision"))
    resolve_md_precision(engine_cfg)
    m = engine_cfg.get("method", "oniom")
    if m not in ("oniom", "qmmm"):
        raise ValueError(f"unknown engine.method {m!r}; use 'oniom' (subtractive, default) or 'qmmm' (additive)")


# --- ASE calculator factory (heavy imports local) ----------------------------------------------

def build_ase_calculator(mlip: str, *, model: Optional[str] = None, precision: str = "auto",
                         device: str = "auto", task: str = "omol"):
    """Return an energy+forces ASE calculator for the ML backend.

    Charge / spin are NOT passed here: fescout's ML PythonForce (fescout.mlmm.build_ml_force) writes them
    onto the per-step ``atoms.info``, and each calculator (MACE-OMOL, ORB, fairchem UMA) reads
    ``atoms.info['charge'] / ['spin']`` at evaluation time.
    """
    m = resolve_mlip(mlip)
    if m == "mm":
        raise ValueError("engine.mlip='mm' is a pure-MM run and has no ML calculator")
    prec = resolve_precision(m, precision)
    mdl = resolve_model(m, model)
    assert mdl is not None  # resolve_model only returns None for 'mm', excluded above
    if m == "mace":
        return _build_mace(mdl, prec, device)
    if m == "uma":
        return _build_uma(mdl, prec, device, task)
    if m == "orb":
        return _build_orb(mdl, prec, device)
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


def _build_mace(model: str, precision: str, device: str):
    """MACE via mace.calculators: MACE-OMOL (default) / MACE-OFF / MACE-MP / local .model or URL."""
    import os
    default_dtype = "float64" if precision == "fp64" else "float32"
    dev = _resolve_device(device)
    try:
        from mace.calculators import mace_mp, mace_off, mace_omol
    except Exception as exc:  # pragma: no cover - exercised only with the heavy env
        raise ImportError(
            "MACE backend needs mace-torch (>=0.3.8): `pip install mace-torch`. Missing: " + str(exc)
        ) from exc

    spec = str(model).strip()
    spec_l = spec.lower()

    # Local file / URL FIRST — a local checkpoint may be named 'off-...'/'mace-off...'; it must load as a
    # file, not be shadowed by the MACE-OFF alias guard below.
    if os.path.exists(spec) or spec.startswith(("http://", "https://")):
        from mace.calculators.mace import MACECalculator
        return MACECalculator(model_paths=spec, device=dev, default_dtype=default_dtype)

    # MACE-OMOL (OMol25; charge/spin conditioned) — the default. "MACE-OMOL-0" -> the extra_large checkpoint.
    if spec_l.startswith("omol:") or spec_l in (
        "mace-omol-0", "mace_omol_0", "maceomol0", "omol-extra_large", "extra_large",
    ):
        alias = spec.split(":", 1)[1].strip().lower() if spec_l.startswith("omol:") else ""
        if alias in ("", "mace-omol-0", "mace_omol_0", "maceomol0"):
            alias = "extra_large"
        return mace_omol(model=alias, device=dev, default_dtype=default_dtype)

    # MACE-OFF (neutral organic) — 'off:<size>' or an explicit alias ending in a size ('off-small',
    # 'mace-off23-large', ...). A non-size 'off-'/'mace-off' spec is NOT treated as MACE-OFF.
    off_size = _mace_off_size_or_none(spec_l)
    if off_size is not None:
        return mace_off(model=off_size, device=dev, default_dtype=default_dtype)

    # MACE-MP (materials) — "mp:medium" or a bare alias like "medium".
    if spec_l.startswith("mp:"):
        alias = spec.split(":", 1)[1].strip() or None
        return mace_mp(model=alias, device=dev, default_dtype=default_dtype)

    # Fall back to MACE-MP alias resolution (e.g. "medium-omat-0"); raises inside mace_mp if unknown.
    return mace_mp(model=spec, device=dev, default_dtype=default_dtype)


# UMA (fairchem) ----------------------------------------------------------------------------------

def _build_uma(model: str, precision: str, device: str, task: str):
    """UMA via fairchem FAIRChemCalculator (an ASE calculator). fp64 uses InferenceSettings(float64)."""
    try:
        from fairchem.core import pretrained_mlip, FAIRChemCalculator
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "UMA backend needs fairchem-core (>=2.0) plus a HuggingFace token for the UMA weights: "
            "`pip install fairchem-core`. Missing: " + str(exc)
        ) from exc

    dev = _resolve_device(device)
    kwargs: Dict[str, Any] = {"device": dev}
    if precision == "fp64":
        # Raise (never silently downgrade) if fp64 base inference is unavailable — a silent fp32 run under a
        # requested fp64 is exactly the precision lie the unified flag exists to prevent.
        try:
            from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "UMA precision fp64 needs fairchem-core's InferenceSettings (>=2.0); upgrade fairchem-core "
                "or set engine.precision fp32. Missing: " + str(exc)
            ) from exc
        kwargs["inference_settings"] = InferenceSettings(base_precision_dtype="float64")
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


def _build_orb(model: str, precision: str, device: str):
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

    # precision is never dropped (a discarded precision= would be a silent numeric change); only the
    # optional `compile` kwarg is probed-and-dropped for older orb-models.
    model_obj = adapter = None
    last_exc = None
    for kw in ({"device": dev, "precision": prec, "compile": False}, {"device": dev, "precision": prec}):
        try:
            out = loader(**kw)
            if isinstance(out, tuple) and len(out) >= 2:
                model_obj, adapter = out[0], out[1]
            else:
                model_obj, adapter = out, None
            break
        except Exception as exc:  # pragma: no cover
            last_exc = exc
            continue
    if model_obj is None:
        raise ImportError(f"failed to load Orb model {model!r}: {last_exc}")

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


def receptive_field_ang(calc, mlip: str):
    """The MLIP's RECEPTIVE FIELD in Angstrom: the distance beyond which the model provably returns zero
    interaction between two atoms. For a message-passing MLIP that is ``r_max x n_layers`` (MACE-OMOL:
    6.0 A x 3 = 18 A).

    ``carve_mm_system`` uses it to exclude from MM only the ML-ML pairs the model actually supplies —
    excluding a pair beyond this range would delete an interaction NEITHER side computes. Returns ``None``
    when the value cannot be read from the calculator, in which case the caller must fall back to excluding
    every ML-ML pair (correct only for a region smaller than the receptive field)."""
    try:
        if resolve_mlip(mlip) == "mace":
            model = (getattr(calc, "models", None) or [None])[0] or getattr(calc, "model", None)
            r_max = float(getattr(model, "r_max"))
            layers = len(getattr(model, "interactions"))
            return r_max * max(1, layers)
    except Exception:
        return None
    return None
