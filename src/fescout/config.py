"""Load system.yaml and merge over defaults (mdflow-style deep-merge, single source of truth)."""
from __future__ import annotations

import os
from typing import Any, Dict

import yaml

from .defaults import (MD_KW, ENGINE_KW, SMWST_KW, SWARM_KW, FES_KW, COMMITTOR_KW, HPC_KW, deep_merge)


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    for key in ("topology", "reactant", "product", "ml_region", "cvs"):
        if key not in cfg:
            raise ValueError(f"system.yaml missing required key: {key!r}")
    cfg["_root"] = os.path.dirname(os.path.abspath(path))
    cfg["_config_path"] = os.path.abspath(path)
    cfg["md"] = deep_merge(MD_KW, cfg.get("md"))
    cfg["engine"] = deep_merge(ENGINE_KW, cfg.get("engine"))
    cfg["smwst"] = deep_merge(SMWST_KW, cfg.get("smwst"))
    cfg["swarm"] = deep_merge(SWARM_KW, cfg.get("swarm"))
    cfg["fes"] = deep_merge(FES_KW, cfg.get("fes"))
    cfg["committor"] = deep_merge(COMMITTOR_KW, cfg.get("committor"))
    cfg["hpc"] = deep_merge(HPC_KW, cfg.get("hpc"))
    # resolve relative input paths against the config dir
    for key in ("topology", "reactant", "product"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(cfg["_root"], cfg[key])
    # `string`-only: optional initial-path intermediate structures (resolved like the endpoints)
    if cfg.get("intermediates"):
        cfg["intermediates"] = [p if os.path.isabs(p) else os.path.join(cfg["_root"], p)
                                for p in cfg["intermediates"]]
    return cfg
