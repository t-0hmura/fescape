"""Load system.yaml and merge over defaults (mdflow-style deep-merge, single source of truth)."""
from __future__ import annotations

import os
import warnings
from typing import Any, Dict

import yaml

from .defaults import (MD_KW, ENGINE_KW, SMWST_KW, SWARM_KW, FES_KW, COMMITTOR_KW,
                       RESTRAINT_FORCE_K, deep_merge)


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    from .backends import resolve_mlip
    mlip = resolve_mlip((cfg.get("engine") or {}).get("mlip", "mace"))
    required = ["topology", "reactant", "product", "cvs"]
    if mlip != "mm":
        required.append("ml_region")   # a pure-MM run defines no ML region
    for key in required:
        if key not in cfg:
            raise ValueError(f"system.yaml missing required key: {key!r}")
    cfg.setdefault("ml_region", [])
    cfg["_root"] = os.path.dirname(os.path.abspath(path))
    cfg["_config_path"] = os.path.abspath(path)
    raw_fes = cfg.get("fes")  # capture the user's fes block before defaults are merged in
    cfg["md"] = deep_merge(MD_KW, cfg.get("md"))
    cfg["engine"] = deep_merge(ENGINE_KW, cfg.get("engine"))
    from .backends import validate_engine
    validate_engine(cfg["engine"])   # fail early on a bad mlip / precision / md_precision
    cfg["smwst"] = deep_merge(SMWST_KW, cfg.get("smwst"))
    cfg["swarm"] = deep_merge(SWARM_KW, cfg.get("swarm"))
    cfg["fes"] = deep_merge(FES_KW, raw_fes)
    cfg["committor"] = deep_merge(COMMITTOR_KW, cfg.get("committor"))
    cfg["restraint_force_k"] = float(cfg.get("restraint_force_k", RESTRAINT_FORCE_K))
    # MBAR must analyze at the SAME temperature production sampled at. The engine (sampling) temperature
    # is the single source of truth; propagate it to the fes/MBAR block unless the user set it explicitly.
    engine_temp = cfg["engine"]["temperature_K"]
    if not (raw_fes and "temperature_K" in raw_fes):
        cfg["fes"]["temperature_K"] = engine_temp
    elif cfg["fes"]["temperature_K"] != engine_temp:
        warnings.warn(
            f"fes.temperature_K ({cfg['fes']['temperature_K']}) != engine.temperature_K ({engine_temp}); "
            "the PMF will be reweighted at a different temperature than it was sampled at.",
            stacklevel=2)
    # resolve relative input paths against the config dir
    for key in ("topology", "reactant", "product"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(cfg["_root"], cfg[key])
    # Resolve the ML region to a plain list of 0-based indices ONCE, so every stage consumes indices (they
    # don't each re-resolve). Accepts a list, {amber_mask}, {residues}, {ligand}, {resname}, {within, of} or
    # {model_pdb}; the coordinate-based forms ({within}/{model_pdb}) define the region from the REACTANT
    # geometry (one fixed set for R and P). The resolved list is part of every stage's fingerprint, so a
    # changed reactant / region re-resolves rather than reusing a stale set.
    from .cvsetup import resolve_ml_atoms
    cfg["ml_region"] = resolve_ml_atoms(cfg["ml_region"], cfg["topology"], coords=cfg["reactant"])
    # `string`-only: optional initial-path intermediate structures (resolved like the endpoints)
    if cfg.get("intermediates"):
        cfg["intermediates"] = [p if os.path.isabs(p) else os.path.join(cfg["_root"], p)
                                for p in cfg["intermediates"]]
    return cfg
