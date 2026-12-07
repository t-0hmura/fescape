"""Load system.yaml and merge over defaults (mdflow-style deep-merge, single source of truth)."""
from __future__ import annotations

import os
import warnings
from typing import Any, Dict

import numpy as np
import yaml

from .defaults import (MD_KW, ENGINE_KW, SMWST_KW, SWARM_KW, FES_KW, COMMITTOR_KW,
                       RESTRAINT_FORCE_K, deep_merge)

# Allowed keys per config block. A key not here is a typo that deep_merge would silently drop (e.g.
# `engine: {charg: -2}` leaves engine.charge at 0 -> wrong electronics, no error). Union both default
# modules (defaults.* drives config; engine_defaults.* drives the engine/FES cores) so every real key is
# accepted. The engine block also accepts these runtime keys the default dicts don't enumerate.
_ENGINE_EXTRA = {"ml_model", "charge", "spin", "task", "device", "nonbonded_method", "backend", "method", "dft"}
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
    from .backends import resolve_mode
    if resolve_mode(cfg["engine"]) == "mlmm" and len(set(cfg["ml_region"])) >= natom:
        raise ValueError("ML/MM needs a nonempty proper subset ml_region; use engine.mode: ml for the full system")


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


def load_config(path: str, *, require_product: bool = True) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    from .backends import resolve_mlip, resolve_mode
    mlip = resolve_mlip((cfg.get("engine") or {}).get("mlip", "uma"))
    mode = resolve_mode(cfg.get("engine") or {})
    required = ["reactant"]
    if mode != "ml":
        required.append("topology")
    if require_product:
        required.extend(["product", "cvs"])
    if mode == "mlmm":
        required.append("ml_region")   # a pure-MM run defines no ML region
    for key in required:
        if key not in cfg:
            raise ValueError(f"system.yaml missing required key: {key!r}")
    cfg.setdefault("ml_region", [])
    cfg.setdefault("topology", cfg["reactant"])
    cfg.setdefault("product", cfg["reactant"])
    cfg.setdefault("cvs", [])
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
    cfg["engine"]["mode"] = mode
    from .backends import resolve_embedding
    cfg["engine"]["embedding"] = resolve_embedding(cfg["engine"])
    prep = cfg["md"].get("preparation", "auto")
    if prep == "auto":
        prep = "input" if mode == "ml" else "mm"
    if prep not in ("mm", "input"):
        raise ValueError("md.preparation must be 'auto', 'mm', or 'input'")
    if mode == "ml" and prep == "mm":
        raise ValueError("engine.mode: ml uses md.preparation: input; pre-equilibrate with fescape md")
    cfg["md"]["preparation"] = prep
    from .backends import validate_engine
    validate_engine(cfg["engine"])   # fail early on a bad mlip / precision / md_precision
    cfg["smwst"] = deep_merge(SMWST_KW, cfg.get("smwst"))
    cfg["swarm"] = deep_merge(SWARM_KW, cfg.get("swarm"))
    cfg["fes"] = deep_merge(FES_KW, raw_fes)
    raw_committor = cfg.get("committor") or {}
    cfg["committor"] = deep_merge(COMMITTOR_KW, raw_committor)
    com = cfg["committor"]
    for key in ("n_shot_points", "n_shots", "max_steps", "check_every", "seed"):
        value = com[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"committor.{key} must be a positive integer")
    if com["source"] not in ("auto", "umbrella", "string"):
        raise ValueError("committor.source must be auto, umbrella or string")
    width = com["selection_width"]
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not np.isfinite(width) or not 0 < width <= 1:
        raise ValueError("committor.selection_width must be in (0,1], in normalized path progress")
    if com["max_time_ps"] is not None:
        value = com["max_time_ps"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError("committor.max_time_ps must be positive and finite")
        if "max_steps" in raw_committor:
            raise ValueError("set either committor.max_time_ps or max_steps, not both")
        from .engine_defaults import ENGINE_KW as _engine_defaults
        dt_fs = cfg["engine"].get("timestep_fs", _engine_defaults["timestep_fs"])
        com["max_steps"] = int(np.ceil(value * 1000.0 / dt_fs))
    def validate_window_force(value, name):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a positive scalar or one value per CV")
        try:
            arr = np.asarray(value, float)
        except (ValueError, TypeError):
            raise ValueError(f"{name} must be numeric") from None
        if arr.ndim > 1 or (arr.ndim == 1 and arr.shape != (len(cfg["cvs"]),)) or not np.isfinite(arr).all() or np.any(arr <= 0):
            raise ValueError(f"{name} must be a positive finite scalar or one value per CV")
    validate_window_force(cfg["fes"]["window_force"], "fes.window_force")
    force_overrides = cfg["fes"].get("window_force_by_index")
    if force_overrides is not None:
        if not isinstance(force_overrides, dict):
            raise ValueError("fes.window_force_by_index must be a mapping")
        seen = set()
        for index, value in force_overrides.items():
            if isinstance(index, bool) or not ((isinstance(index, int) and index >= 0) or (isinstance(index, str) and index.isdigit())):
                raise ValueError("fes.window_force_by_index keys must be nonnegative integers")
            if int(index) in seen:
                raise ValueError("fes.window_force_by_index repeats a window index")
            seen.add(int(index))
            validate_window_force(value, f"fes.window_force_by_index[{index}]")
    _seed_force = cfg.get("restraint_force_k", RESTRAINT_FORCE_K)
    if (isinstance(_seed_force, bool) or not isinstance(_seed_force, (int, float)) or
            not np.isfinite(_seed_force) or _seed_force <= 0):
        raise ValueError(
            f"restraint_force_k must be positive and finite, got {_seed_force!r}.")
    cfg["restraint_force_k"] = float(_seed_force)
    # MBAR must analyze at the SAME temperature production sampled at. The engine (sampling) temperature
    # is the single source of truth; propagate it to the fes/MBAR block unless the user set it explicitly.
    engine_temp = cfg["engine"]["temperature_K"]
    md_temp = cfg["md"]["temperature_K"]
    for _name, _temperature in (
            ("engine.temperature_K", engine_temp), ("md.temperature_K", md_temp)):
        if (isinstance(_temperature, bool) or not isinstance(_temperature, (int, float)) or
                not np.isfinite(_temperature) or _temperature <= 0):
            raise ValueError(f"{_name} must be positive and finite, got {_temperature!r}.")
    if not (raw_fes and "temperature_K" in raw_fes):
        cfg["fes"]["temperature_K"] = engine_temp
    else:
        _fes_temp = cfg["fes"]["temperature_K"]
        if (isinstance(_fes_temp, bool) or not isinstance(_fes_temp, (int, float)) or
                not np.isfinite(_fes_temp) or _fes_temp <= 0):
            raise ValueError(f"fes.temperature_K must be positive and finite, got {_fes_temp!r}.")
        if _fes_temp != engine_temp:
            raise ValueError(
                f"fes.temperature_K ({_fes_temp}) must match engine.temperature_K ({engine_temp}); "
                "bias-only MBAR cannot reweight temperature without the physical potential energies.")
    # Fail fast on a bad MBAR device (else the error would surface only at the end-of-run MBAR solve).
    _mbar_dev = str(cfg["fes"].get("mbar_device", "auto")).lower()
    if _mbar_dev not in ("auto", "gpu", "cpu"):
        raise ValueError(f"fes.mbar_device {cfg['fes']['mbar_device']!r} must be 'auto', 'gpu', or 'cpu'.")
    _steps = cfg["fes"].get("window_steps")
    _equil = cfg["fes"].get("window_equil_steps")
    if isinstance(_steps, bool) or not isinstance(_steps, int) or _steps <= 0:
        raise ValueError(f"fes.window_steps must be a positive integer, got {_steps!r}.")
    if isinstance(_equil, bool) or not isinstance(_equil, int) or _equil < 0:
        raise ValueError(f"fes.window_equil_steps must be a nonnegative integer, got {_equil!r}.")
    for _stride in ("sample_stride", "record_stride", "energy_stride"):
        _value = cfg["fes"].get(_stride)
        if _value is None and _stride == "sample_stride":
            continue
        if isinstance(_value, bool) or not isinstance(_value, int) or _value < 0:
            raise ValueError(f"fes.{_stride} must be a nonnegative integer"
                             f"{' or null' if _stride == 'sample_stride' else ''}, got {_value!r}.")
        if _stride == "sample_stride" and _value == 0:
            raise ValueError("fes.sample_stride must be positive when explicitly set.")
    if cfg["fes"]["energy_stride"] > 0 and cfg["fes"]["record_stride"] == 0:
        raise ValueError("fes.energy_stride requires fes.record_stride > 0 so energy events have a recorder.")
    _per_window = cfg["fes"].get("window_steps_by_index") or {}
    if not isinstance(_per_window, dict):
        raise ValueError("fes.window_steps_by_index must be a map of nonnegative window index to steps.")
    _seen_indices = set()
    for _index, _value in _per_window.items():
        if isinstance(_index, bool) or not (
                isinstance(_index, int) or
                isinstance(_index, str) and _index.isdigit()):
            raise ValueError(
                f"fes.window_steps_by_index key {_index!r} must be a nonnegative integer.")
        _normalized_index = int(_index)
        if _normalized_index in _seen_indices:
            raise ValueError(
                f"fes.window_steps_by_index repeats logical window {_normalized_index}.")
        _seen_indices.add(_normalized_index)
        if isinstance(_value, bool) or not isinstance(_value, int) or _value <= 0:
            raise ValueError(f"fes.window_steps_by_index[{_index!r}] must be a positive integer, "
                             f"got {_value!r}.")
    _n_bins = cfg["fes"].get("n_bins_s")
    if isinstance(_n_bins, bool) or not isinstance(_n_bins, int) or _n_bins < 3:
        raise ValueError(f"fes.n_bins_s must be an integer >= 3, got {_n_bins!r}.")
    _pcv_lambda = cfg["fes"].get("pcv_lambda")
    if (_pcv_lambda is not None and
            (isinstance(_pcv_lambda, bool) or not isinstance(_pcv_lambda, (int, float)) or
             not np.isfinite(_pcv_lambda) or _pcv_lambda <= 0)):
        raise ValueError(
            f"fes.pcv_lambda must be positive and finite or null, got {_pcv_lambda!r}.")
    if not isinstance(cfg["fes"].get("decorrelate"), bool):
        raise ValueError("fes.decorrelate must be true or false.")
    blocks = cfg["fes"]["convergence_blocks"]
    if isinstance(blocks, bool) or not isinstance(blocks, int) or blocks < 0 or blocks == 1:
        raise ValueError("fes.convergence_blocks must be 0 (off) or an integer >= 2")
    _min_eff = cfg["fes"].get("min_effective_samples")
    if isinstance(_min_eff, bool) or not isinstance(_min_eff, int) or _min_eff < 1:
        raise ValueError(f"fes.min_effective_samples must be a positive integer, got {_min_eff!r}.")
    _min_overlap = cfg["fes"].get("min_neighbor_overlap")
    if (isinstance(_min_overlap, bool) or not isinstance(_min_overlap, (int, float)) or
            not np.isfinite(_min_overlap) or not 0 <= _min_overlap < 1):
        raise ValueError(
            f"fes.min_neighbor_overlap must be in [0, 1), got {_min_overlap!r}.")
    if not isinstance(cfg["fes"].get("require_internal_maximum"), bool):
        raise ValueError("fes.require_internal_maximum must be true or false.")
    _init_method = str(cfg["swarm"].get("initialize_method", "steered_md")).lower()
    if _init_method not in ("steered_md", "minimize"):
        raise ValueError(
            f"swarm.initialize_method must be 'steered_md' or 'minimize', got {_init_method!r}.")
    for _name in ("steer_steps", "steer_stages", "seed_check_stride"):
        _value = cfg["swarm"].get(_name)
        if isinstance(_value, bool) or not isinstance(_value, int) or _value <= 0:
            raise ValueError(f"swarm.{_name} must be a positive integer, got {_value!r}.")
    if cfg["swarm"]["steer_stages"] > cfg["swarm"]["steer_steps"]:
        raise ValueError("swarm.steer_stages cannot exceed swarm.steer_steps.")
    _seed_fraction = cfg["swarm"].get("seed_max_spacing_fraction")
    if (_seed_fraction is not None and
            (isinstance(_seed_fraction, bool) or not isinstance(_seed_fraction, (int, float)) or
             not np.isfinite(_seed_fraction) or _seed_fraction < 0)):
        raise ValueError(
            "swarm.seed_max_spacing_fraction must be a nonnegative finite number or null.")
    # resolve relative input paths against the config dir
    for key in ("topology", "reactant", "product"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(cfg["_root"], cfg[key])
    # Resolve the ML region to a plain list of 0-based indices ONCE, so every stage consumes indices (they
    # don't each re-resolve). Accepts a list, {amber_mask}, {residues}, {ligand}, {resname}, {within, of} or
    # {model_pdb}; the coordinate-based forms ({within}/{model_pdb}) define the region from the REACTANT
    # geometry (one fixed set for R and P). The resolved list is part of every stage's fingerprint, so a
    # changed reactant / region re-resolves rather than reusing a stale set.
    if cfg.get("intermediates"):
        cfg["intermediates"] = [p if os.path.isabs(p) else os.path.join(cfg["_root"], p)
                                for p in cfg["intermediates"]]
    cfg["ml_region"] = _resolve_ml_region_union(cfg) if mode == "mlmm" else []
    if mode == "mlmm" and not cfg["ml_region"]:
        raise ValueError(
            "ML/MM needs a nonempty proper subset ml_region. Fill in ml_region (the template ships it empty), "
            "or set engine.mlip: mm for pure MM or engine.mode: ml for full-system ML.")
    _validate_atom_indices(cfg)   # best-effort CV + ml_region bounds check (skipped if topology unloadable)
    if mode == "ml":
        charge = cfg["engine"].get("charge", "auto")
        if charge == "auto":
            raise ValueError("pure ML requires an explicit integer engine.charge for the complete system")
        spin = cfg["engine"].get("spin", 1)
        if isinstance(charge, bool) or not isinstance(charge, int):
            raise ValueError("engine.charge must be an integer")
        if isinstance(spin, bool) or not isinstance(spin, int) or spin < 1:
            raise ValueError("engine.spin must be a positive integer multiplicity")
    else:
        _resolve_engine_charge(cfg)
    # `string`-only: optional initial-path intermediate structures (resolved like the endpoints)
    if cfg.get("intermediates"):
        cfg["intermediates"] = [p if os.path.isabs(p) else os.path.join(cfg["_root"], p)
                                for p in cfg["intermediates"]]
    return cfg
