"""Load system.yaml and merge over defaults (mdflow-style deep-merge, single source of truth)."""
from __future__ import annotations

import os
import warnings
from typing import Any, Dict

import yaml

from .defaults import (MD_KW, ENGINE_KW, SMWST_KW, SWARM_KW, FES_KW, COMMITTOR_KW,
                       RESTRAINT_FORCE_K, deep_merge)

# Allowed keys per config block. A key not here is a typo that deep_merge would silently drop (e.g.
# `engine: {charg: -2}` leaves engine.charge at 0 -> wrong electronics, no error). Union both default
# modules (defaults.* drives config; engine_defaults.* drives the engine/FES cores) so every real key is
# accepted. The engine block also accepts these runtime keys the default dicts don't enumerate.
_ENGINE_EXTRA = {"ml_model", "charge", "spin", "task", "device", "nonbonded_method", "backend", "method"}
_CV_ARITY = {"distance": (1, 2), "distance_difference": (2, 2), "torsion": (1, 4), "coordination": (None, 2)}


def _allowed(name: str) -> set:
    from . import engine_defaults as _ed
    base = {"engine": set(ENGINE_KW) | set(_ed.ENGINE_KW) | _ENGINE_EXTRA,
            "smwst": set(SMWST_KW) | set(_ed.SMWST_KW), "swarm": set(SWARM_KW) | set(_ed.SWARM_KW),
            "fes": set(FES_KW) | set(_ed.FES_KW), "committor": set(COMMITTOR_KW)}
    return base[name]


def _reject_unknown_keys(name: str, block: Any) -> None:
    if not isinstance(block, dict):
        return
    unknown = set(block) - _allowed(name)
    if unknown:
        raise ValueError(
            f"unknown key(s) in the '{name}' block: {sorted(unknown)}. A misspelled key is silently dropped "
            f"and the default used (e.g. 'charg' would leave engine.charge at 0). Allowed: {sorted(_allowed(name))}."
        )


def _validate_cvs(cvs: Any) -> None:
    """Check every CV's kind + atom-group ARITY at load (a wrong arity otherwise fails deep in a stage)."""
    if not isinstance(cvs, list):
        raise ValueError("'cvs' must be a list of CV specs")
    for i, sp in enumerate(cvs):
        kind = sp.get("kind")
        if kind not in _CV_ARITY:
            raise ValueError(f"cv[{i}]: unknown kind {kind!r}; expected one of {sorted(_CV_ARITY)}")
        if kind == "coordination":
            # `coordination` has a value() (a usable readout) but no OpenMM restraint force, so SMwST /
            # umbrella cannot drive it. Reject at load rather than after the (expensive) MM prep, when the
            # engine build would otherwise be the first to notice.
            raise ValueError(f"cv[{i}] ({kind}): 'coordination' cannot be restrained, so it is not a valid "
                             "SMwST/umbrella CV; use distance, distance_difference, or torsion.")
        groups = sp.get("atoms")
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"cv[{i}] ({kind}): 'atoms' must be a non-empty list of atom groups")
        n_groups, per_group = _CV_ARITY[kind]
        if n_groups is not None and len(groups) != n_groups:
            raise ValueError(f"cv[{i}] ({kind}): expected {n_groups} atom group(s), got {len(groups)}")
        for g in groups:
            if len(g) != per_group:
                raise ValueError(f"cv[{i}] ({kind}): each atom group needs {per_group} indices, got {len(g)}: {g}")
        # A user `period` is applied by MBAR (it wraps the CV difference) but NOT by the OpenMM restraint:
        # distance restraints are non-periodic harmonics and the torsion restraint is a fixed 2*pi cosine.
        # A period the sampling force does not honor makes the analysis bias disagree with what was sampled.
        if "period" in sp and sp["period"] is not None:
            if kind != "torsion":
                raise ValueError(f"cv[{i}] ({kind}): a 'period' is only meaningful for a torsion CV; the "
                                 "OpenMM restraint for a distance/distance_difference is non-periodic.")
            if abs(float(sp["period"]) - 2.0 * 3.141592653589793) > 1e-6:
                raise ValueError(f"cv[{i}] (torsion): 'period' must be 2*pi (the OpenMM cosine restraint is "
                                 "2*pi-periodic); a reduced period would not match the sampled potential.")


def _resolve_ml_region_union(cfg: dict) -> list:
    """Resolve ml_region to one fixed atom list, taking the UNION over every endpoint for a
    coordinate-based selector.

    A ``{within: r, of: ...}`` region resolved from the reactant alone omits any residue that only comes
    within r of the reactive centre later — that residue would then stay MM for the whole reaction even
    though it is in contact at the transition state or product. The ML atom set must nevertheless be FIXED
    during dynamics (a membership that changes with geometry makes the Hamiltonian discontinuous), so the
    union is computed once here and every stage consumes the same indices. Non-coordinate selectors (an
    explicit list, amber_mask, residues, resname, ligand) do not depend on geometry and resolve once.
    """
    from .cvsetup import resolve_ml_atoms
    spec = cfg["ml_region"]
    coord_based = isinstance(spec, dict) and ({"within", "model_pdb"} & set(spec))
    # `intermediates` are still config-relative at this point (they are made absolute further down), so
    # only paths that actually exist are consulted; a missing one must not break the load.
    endpoints = [cfg["reactant"]] if not coord_based else [
        c for c in [cfg["reactant"], cfg.get("product"), *(cfg.get("intermediates") or [])]
        if c and os.path.exists(c)
    ] or [cfg["reactant"]]
    resolved, per_endpoint = set(), {}
    for c in endpoints:
        got = resolve_ml_atoms(spec, cfg["topology"], coords=c)
        per_endpoint[c] = len(got)
        resolved |= set(int(a) for a in got)
    out = sorted(resolved)   # sorted + deduplicated: parmed slices the model system in topology order,
                             # so an unsorted list would pair coordinates with the wrong model atoms
    if coord_based and len(per_endpoint) > 1 and len(set(per_endpoint.values())) > 1:
        warnings.warn(
            f"ml_region {spec} resolves to different atom counts per endpoint "
            f"({ {os.path.basename(k): v for k, v in per_endpoint.items()} }); using their union of "
            f"{len(out)} atoms so the ML region is identical in every window.", stacklevel=2)
    return out


def _validate_atom_indices(cfg: Dict[str, Any]) -> None:
    """Best-effort: if the topology is loadable, assert every CV + ml_region atom index is in range and
    non-negative (a negative index silently numpy-wraps to the wrong atom). Skipped if parmed/topology
    is unavailable (thin CI), so the check never breaks a metadata-only load."""
    if not os.path.exists(cfg["topology"]):
        return
    try:
        import parmed
        natom = len(parmed.load_file(cfg["topology"]).atoms)
    except Exception:
        return
    idxs = [(f"cv '{sp.get('name', sp['kind'])}'", a) for sp in cfg["cvs"] for g in sp["atoms"] for a in g]
    idxs += [("ml_region", a) for a in (cfg.get("ml_region") or [])]
    for where, a in idxs:
        if not (0 <= int(a) < natom):
            raise ValueError(f"{where}: atom index {a} out of range for topology with {natom} atoms "
                             f"(indices are 0-based; a negative index would wrap to the wrong atom).")


def _resolve_engine_charge(cfg: Dict[str, Any]) -> None:
    """Resolve ``engine.charge``. ``charge: auto`` derives the integer ML-region charge from RESIDUE formal
    charges (the physically correct way — summing MM partial charges over a backbone-cut region gives a
    non-integer and ignores the neutral link-H). An explicit integer is kept, but warns if it disagrees with
    the residue-formal value (topology loadable). Skipped for a pure-mm run / empty region."""
    from .backends import resolve_mlip
    ch = cfg["engine"].get("charge", 0)
    if resolve_mlip(cfg["engine"].get("mlip", "uma")) == "mm" or not cfg.get("ml_region"):
        if ch == "auto":
            cfg["engine"]["charge"] = 0
        return
    formal = None
    if os.path.exists(cfg["topology"]) and os.path.exists(cfg["reactant"]):
        try:
            import parmed
            from .cvsetup import formal_region_charge
            parm = parmed.load_file(cfg["topology"], xyz=cfg["reactant"])
            formal = formal_region_charge(parm, cfg["ml_region"], cfg.get("ligand_charge"))
        except Exception:
            formal = None
    if ch == "auto":
        if formal is None:
            # Metadata-only load (topology not present/loadable, e.g. a schema check): cannot derive the
            # charge here. Leave a resolvable sentinel of 0 with a loud warning; a real run has a loadable
            # topology and resolves the correct integer. The engine also re-derives, so this never reaches
            # a GPU run with the wrong charge silently.
            warnings.warn("engine.charge: auto could not derive the ML-region charge (topology/reactant "
                          "not loadable here); leaving 0 for this metadata-only load.", stacklevel=2)
            cfg["engine"]["charge"] = 0
        else:
            cfg["engine"]["charge"] = formal
    elif isinstance(ch, str):
        raise ValueError(f"engine.charge {ch!r} is not an integer or 'auto'.")
    elif isinstance(ch, bool) or int(ch) != ch:
        # a non-integer charge would be silently truncated toward zero by int() before the MLIP sees it
        # (charge: -1.9 -> -1), changing the electronic state without any error.
        raise ValueError(f"engine.charge must be an integer or 'auto', got {ch!r}.")
    elif formal is not None and int(ch) != formal:
        warnings.warn(
            f"engine.charge={ch} but the ML region's residue formal charge is {formal:+d}. Using your "
            f"explicit {ch}. When the region cuts residues, the residue-formal value is the physically "
            f"correct integer charge (partial-charge sums split a residue's charge across the cut) — set "
            f"engine.charge: auto to use it, or ligand_charge:{{RESNAME: q}} for a non-standard residue.",
            stacklevel=2)
    sp = cfg["engine"].get("spin", 1)
    if isinstance(sp, bool) or not isinstance(sp, int) or sp < 1:
        # int() truncation (spin: 1.9 -> 1) would silently change the multiplicity; require a positive int
        raise ValueError(f"engine.spin must be a positive integer multiplicity, got {sp!r}.")


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    from .backends import resolve_mlip
    mlip = resolve_mlip((cfg.get("engine") or {}).get("mlip", "uma"))
    required = ["topology", "reactant", "product", "cvs"]
    if mlip != "mm":
        required.append("ml_region")   # a pure-MM run defines no ML region
    for key in required:
        if key not in cfg:
            raise ValueError(f"system.yaml missing required key: {key!r}")
    cfg.setdefault("ml_region", [])
    # Validate the RAW user blocks before deep_merge hides typos: reject unknown keys (a misspelled
    # engine.charge is otherwise dropped -> wrong charge, no error) and check CV kind/arity.
    for _blk in ("engine", "smwst", "swarm", "fes", "committor"):
        _reject_unknown_keys(_blk, cfg.get(_blk))
    _validate_cvs(cfg["cvs"])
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
    # Fail fast on a bad MBAR device (else the error would surface only at the end-of-run MBAR solve).
    _mbar_dev = str(cfg["fes"].get("mbar_device", "auto")).lower()
    if _mbar_dev not in ("auto", "gpu", "cpu"):
        raise ValueError(f"fes.mbar_device {cfg['fes']['mbar_device']!r} must be 'auto', 'gpu', or 'cpu'.")
    # resolve relative input paths against the config dir
    for key in ("topology", "reactant", "product"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(cfg["_root"], cfg[key])
    # Resolve the ML region to a plain list of 0-based indices ONCE, so every stage consumes indices (they
    # don't each re-resolve). Accepts a list, {amber_mask}, {residues}, {ligand}, {resname}, {within, of} or
    # {model_pdb}; the coordinate-based forms ({within}/{model_pdb}) define the region from the REACTANT
    # geometry (one fixed set for R and P). The resolved list is part of every stage's fingerprint, so a
    # changed reactant / region re-resolves rather than reusing a stale set.
    cfg["ml_region"] = _resolve_ml_region_union(cfg)
    _validate_atom_indices(cfg)   # best-effort CV + ml_region bounds check (skipped if topology unloadable)
    _resolve_engine_charge(cfg)   # engine.charge: auto -> residue-formal-charge; warn on an explicit mismatch
    # `string`-only: optional initial-path intermediate structures (resolved like the endpoints)
    if cfg.get("intermediates"):
        cfg["intermediates"] = [p if os.path.isabs(p) else os.path.join(cfg["_root"], p)
                                for p in cfg["intermediates"]]
    return cfg
