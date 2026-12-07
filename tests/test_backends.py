"""Backend resolution logic — pure, thin-import-safe (runs on the CPU CI runner, no torch/ML stack).

These test the model/precision/mode resolution that decides which backend + weights + precision a run uses;
the actual ML calculators are exercised by the GPU smoke (tests/test_backend_smoke.py, skipped in CI).
"""
import textwrap

import pytest

from fescape.backends import (
    DEFAULT_MODEL,
    DEFAULT_PRECISION,
    build_ase_calculator,
    resolve_md_precision,
    resolve_mlip,
    resolve_model,
    resolve_precision,
    validate_engine,
)


# --- resolve_mlip ------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expect", [
    (None, "uma"), ("mace", "mace"), ("UMA", "uma"), ("orb", "orb"),
    ("mm", "mm"), ("none", "mm"), ("mm-only", "mm"),
])
def test_resolve_mlip(raw, expect):
    assert resolve_mlip(raw) == expect


def test_resolve_mlip_rejects_unknown():
    with pytest.raises(ValueError):
        resolve_mlip("gnina")


# --- resolve_precision (per-backend 'auto' mirrors pdb2reaction) --------------------------------

def test_precision_auto_defaults_to_fp32_for_md():
    # fescape runs pure MD (no Hessian), so every backend defaults to fp32 (~1.6-2.3x faster, negligible
    # force error) — unlike pdb2reaction, which defaults MACE/ORB to fp64 for its finite-difference Hessian.
    assert resolve_precision("uma", "auto") == "fp32"
    assert resolve_precision("orb", "auto") == "fp32"
    assert resolve_precision("mace", "auto") == "fp32"
    assert resolve_precision("mace", None) == "fp32"        # None behaves like 'auto'


def test_precision_explicit_wins():
    assert resolve_precision("uma", "fp64") == "fp64"
    assert resolve_precision("mace", "fp32") == "fp32"


def test_precision_rejects_garbage():
    with pytest.raises(ValueError):
        resolve_precision("mace", "float64")


def test_default_precision_is_fp32_for_md():
    # fescape defaults every backend to fp32 for MD (no Hessian); fp64 stays available via engine.precision.
    # gpu4pyscf DFT runs only in fp64.
    assert DEFAULT_PRECISION == {"mace": "fp32", "uma": "fp32", "orb": "fp32", "dft": "fp64"}


# --- resolve_model (default aligned with p2r; explicit passes through) --------------------------

def test_model_defaults_aligned_with_p2r():
    assert DEFAULT_MODEL["mace"] == "MACE-OMOL-0"
    assert DEFAULT_MODEL["uma"] == "uma-s-1p2"
    assert DEFAULT_MODEL["orb"] == "orb_v3_conservative_omol"


@pytest.mark.parametrize("mlip", ["mace", "uma", "orb"])
def test_model_auto_and_empty_give_default(mlip):
    assert resolve_model(mlip, None) == DEFAULT_MODEL[mlip]
    assert resolve_model(mlip, "") == DEFAULT_MODEL[mlip]
    assert resolve_model(mlip, "auto") == DEFAULT_MODEL[mlip]


def test_model_explicit_passes_through():
    assert resolve_model("uma", "uma-m-1p1") == "uma-m-1p1"
    assert resolve_model("uma", "uma-s-1p1") == "uma-s-1p1"
    assert resolve_model("mace", "off:small") == "off:small"


def test_model_for_mm_is_none():
    assert resolve_model("mm", None) is None


# --- resolve_md_precision (OpenMM platform, decoupled from MLIP precision) ----------------------

def test_md_precision_auto_is_mode_adaptive():
    assert resolve_md_precision({"mlip": "mace"}) == "double"   # ML/MM -> double (stable)
    assert resolve_md_precision({"mlip": "uma"}) == "double"
    assert resolve_md_precision({"mlip": "orb"}) == "double"
    assert resolve_md_precision({"mlip": "mm"}) == "mixed"      # pure MM -> mixed (fast/light for huge systems)


def test_md_precision_explicit_wins():
    assert resolve_md_precision({"mlip": "mm", "md_precision": "double"}) == "double"
    assert resolve_md_precision({"mlip": "mace", "md_precision": "mixed"}) == "mixed"


def test_md_precision_rejects_mlip_token():
    # a common mistake: putting the MLIP token where the platform token goes
    with pytest.raises(ValueError):
        resolve_md_precision({"mlip": "mace", "md_precision": "fp64"})


# --- validate_engine ---------------------------------------------------------------------------

def test_validate_engine_accepts_good_and_rejects_bad():
    validate_engine({"mlip": "uma", "precision": "fp64", "md_precision": "auto",
                     "mlip_compile": True})                                         # ok, no raise
    validate_engine({"mlip": "mm"})                                                 # ok
    with pytest.raises(ValueError):
        validate_engine({"mlip": "orb", "precision": "float64"})                    # bad precision token
    with pytest.raises(ValueError):
        validate_engine({"mlip": "xyz"})                                            # bad backend
    with pytest.raises(ValueError, match="mlip_compile"):
        validate_engine({"mlip": "uma", "mlip_compile": "yes"})
    with pytest.raises(ValueError, match="no MLIP"):
        validate_engine({"mlip": "mm", "mlip_compile": True})


@pytest.mark.parametrize("mlip,builder_name", [
    ("mace", "_build_mace"), ("uma", "_build_uma"), ("orb", "_build_orb"),
])
def test_build_ase_calculator_propagates_mlip_compile(monkeypatch, mlip, builder_name):
    import fescape.backends as backends
    seen = {}

    def fake(*args):
        seen["args"] = args
        return object()

    monkeypatch.setattr(backends, builder_name, fake)
    build_ase_calculator(mlip, mlip_compile=True)
    assert seen["args"][{"mace": 3, "uma": 4, "orb": 3}[mlip]] is True


@pytest.mark.parametrize("compile_requested", [False, True])
@pytest.mark.parametrize("precision,dtype", [("fp32", "float32"), ("fp64", "float64")])
def test_uma_settings_do_not_depend_on_upstream_named_preset(monkeypatch, compile_requested, precision, dtype):
    """An upstream preset that enables compile must not override the user's explicit false."""
    import sys
    from types import ModuleType, SimpleNamespace
    import fescape.backends as backends

    seen = {}

    def predictor(model, **kwargs):
        seen.update(kwargs)
        return object()

    modules = {}
    for name in ("fairchem", "fairchem.core", "fairchem.core.units", "fairchem.core.units.mlip_unit",
                 "fairchem.core.units.mlip_unit.api", "fairchem.core.units.mlip_unit.api.inference"):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules["fairchem.core"].pretrained_mlip = SimpleNamespace(get_predict_unit=predictor)
    modules["fairchem.core"].FAIRChemCalculator = lambda unit, task_name: (unit, task_name)
    modules["fairchem.core.units.mlip_unit.api.inference"].InferenceSettings = SimpleNamespace
    monkeypatch.setattr(backends, "_resolve_device", lambda _: "cpu")
    result = backends._build_uma("uma-s-1p2", precision, "cpu", "omol", compile_requested)
    settings = seen["inference_settings"]
    assert settings.compile is compile_requested
    assert settings.base_precision_dtype == dtype
    assert settings.tf32 is False and settings.nitro is False
    # fairchem's full-FP32 fast path: merged MoLE experts, no activation checkpointing.
    assert settings.merge_mole is True and settings.activation_checkpointing is False
    assert result[1] == "omol"
    backends._build_uma("uma-s-1p2p1", "fp32", "cpu", "omol", False, True)
    assert seen["inference_settings"].nitro is True and seen["inference_settings"].tf32 is True


def test_mace_uses_cuequivariance_and_skips_stress(monkeypatch):
    import sys
    from types import ModuleType
    import fescape.backends as backends

    seen = {}
    module = ModuleType("mace.calculators")
    module.mace_omol = lambda **kwargs: seen.update(kwargs) or "calc"
    module.mace_mp = module.mace_off = module.mace_omol
    monkeypatch.setitem(sys.modules, "mace", ModuleType("mace"))
    monkeypatch.setitem(sys.modules, "mace.calculators", module)
    monkeypatch.setattr(backends, "_resolve_device", lambda device: device)
    assert backends._build_mace("MACE-OMOL-0", "fp32", "cuda", False, True) == "calc"
    assert seen["enable_cueq"] is True and seen["compute_stress"] is False and "compile_mode" not in seen
    backends._build_mace("MACE-OMOL-0", "fp32", "cpu", True, "auto")
    assert seen["enable_cueq"] is False and seen["compile_mode"] == "default"


def test_mlip_acceleration_settings_are_validated():
    validate_engine({"mlip": "mace", "mace_cueq": True})
    validate_engine({"mlip": "uma", "ml_model": "uma-s-1p2p1", "uma_nitro": True})
    for bad, match in (({"mlip": "mace", "mace_cueq": "yes"}, "mace_cueq"),
                       ({"mlip": "uma", "mace_cueq": True}, "mace_cueq"),
                       ({"mlip": "uma", "uma_nitro": True}, "uma-s-1p2p1"),
                       ({"mlip": "mace", "uma_nitro": True}, "uma_nitro"),
                       ({"mlip": "uma", "ml_model": "uma-s-1p2p1", "uma_nitro": True, "precision": "fp64"},
                        "TF32")):
        with pytest.raises(ValueError, match=match):
            validate_engine(bad)


# --- build_ase_calculator ----------------------------------------------------------------------

def test_build_ase_calculator_mm_has_no_calc():
    with pytest.raises(ValueError):
        build_ase_calculator("mm")


@pytest.mark.parametrize("spec,expect", [
    ("off:small", "small"), ("off:medium", "medium"), ("off:large", "large"),
    ("off-small", "small"), ("mace-off23-large", "large"), ("mace-off24-medium", "medium"),
    ("off:huge", None),                      # unknown size -> not a valid MACE-OFF spec (no silent 'small')
    ("mace-off-finetuned.pt", None),         # a local checkpoint name -> must NOT resolve to foundation OFF
    ("mace-omol-0", None), ("medium-omat-0", None),
])
def test_mace_off_size_or_none(spec, expect):
    from fescape.backends import _mace_off_size_or_none
    assert _mace_off_size_or_none(spec) == expect


@pytest.mark.parametrize("mlip,lib", [
    ("mace", "mace.calculators"), ("uma", "fairchem.core"), ("orb", "orb_models.forcefield"),
])
def test_build_ase_calculator_without_backend_raises_import(mlip, lib):
    # In the thin CI env none of mace-torch / fairchem / orb-models is installed, so construction must fail
    # with a clear ImportError (never a silent wrong calculator). If a backend IS installed locally it would
    # instead try to load weights, so skip that case to keep the test hermetic.
    import importlib
    try:
        importlib.import_module(lib)
    except ImportError:
        with pytest.raises(ImportError):
            build_ase_calculator(mlip)
    else:
        pytest.skip(f"{mlip} backend ({lib}) is installed locally; import-guard path not exercised")


# --- config integration ------------------------------------------------------------------------

def _write(tmp_path, body):
    p = tmp_path / "system.yaml"
    p.write_text(textwrap.dedent(body))
    return str(p)


def test_config_backend_defaults(tmp_path):
    from fescape.config import load_config
    (tmp_path / "t.prmtop").write_text("")
    (tmp_path / "r.rst7").write_text("")
    (tmp_path / "p.rst7").write_text("")
    cfg = load_config(_write(tmp_path, """
        topology: t.prmtop
        reactant: r.rst7
        product: p.rst7
        ml_region: [0, 1, 2]
        cvs:
          - {kind: distance, atoms: [[0, 1]], name: cv0}
    """))
    assert cfg["engine"]["mlip"] == "uma"   # package default backend
    assert cfg["engine"]["precision"] == "auto"
    assert cfg["engine"]["mlip_compile"] is False
    assert cfg["engine"]["md_precision"] == "auto"
    # ml_model is absent at the config level (the full engine defaults are applied when the engine is
    # built); an absent/None model resolves to the backend default.
    assert resolve_model("uma", cfg["engine"].get("ml_model")) == "uma-s-1p2"


def test_config_mm_only_needs_no_ml_region(tmp_path):
    from fescape.config import load_config
    (tmp_path / "t.prmtop").write_text("")
    (tmp_path / "r.rst7").write_text("")
    (tmp_path / "p.rst7").write_text("")
    cfg = load_config(_write(tmp_path, """
        topology: t.prmtop
        reactant: r.rst7
        product: p.rst7
        cvs:
          - {kind: distance, atoms: [[0, 1]], name: cv0}
        engine: {mlip: mm}
    """))
    assert cfg["engine"]["mlip"] == "mm"
    assert cfg["ml_region"] == []                       # defaulted, not required for a pure-MM run
    assert resolve_md_precision(cfg["engine"]) == "mixed"


def test_mm_prep_fingerprint_tracks_resolved_md_precision(tmp_path):
    # md_precision: auto resolves to 'double' for ML/MM and 'mixed' for a pure mm run, so the MM-prep
    # restart fingerprint must differ between mlip: mace and mlip: mm even though the raw token is 'auto'
    # for both (otherwise a mace<->mm switch silently reuses endpoints prepared at the other precision).
    from fescape.config import load_config
    from fescape.pipeline import _expected_fp
    for f in ("t.prmtop", "r.rst7", "p.rst7"):
        (tmp_path / f).write_text("x")

    def cfg(mlip):
        return load_config(_write(tmp_path, f"""
            topology: t.prmtop
            reactant: r.rst7
            product: p.rst7
            ml_region: [0, 1, 2]
            cvs: [{{kind: distance, atoms: [[0, 1]], name: cv0}}]
            engine: {{mlip: {mlip}, md_precision: auto}}
        """))

    assert _expected_fp(cfg("mace"), tmp_path, "minimize", {}) != _expected_fp(cfg("mm"), tmp_path, "minimize", {})


def test_config_resolves_ml_region_spec(tmp_path, monkeypatch):
    # load_config must route ml_region through resolve_ml_atoms (list | {amber_mask} | {residues}) so every
    # stage gets a plain index list. Stub resolve_ml_atoms (the mask/residue forms need ParmEd) and check it
    # receives the raw spec + the resolved absolute topology path.
    import fescape.cvsetup as cv
    from fescape.config import load_config
    seen = {}

    def fake_resolve(spec, topology, coords=None):
        seen["spec"] = spec
        seen["topology"] = topology
        seen["coords"] = coords
        return [7, 8, 9]

    monkeypatch.setattr(cv, "resolve_ml_atoms", fake_resolve)
    for f in ("t.prmtop", "r.rst7", "p.rst7"):
        (tmp_path / f).write_text("")
    cfg = load_config(_write(tmp_path, """
        topology: t.prmtop
        reactant: r.rst7
        product: p.rst7
        ml_region: {amber_mask: ":LIG"}
        cvs: [{kind: distance, atoms: [[0, 1]], name: cv0}]
    """))
    assert seen["spec"] == {"amber_mask": ":LIG"}      # raw spec reached the resolver
    assert seen["topology"].endswith("t.prmtop") and seen["topology"].startswith("/")  # resolved abs path
    assert seen["coords"].endswith("r.rst7")           # reactant coords passed for {within}/{model_pdb}
    assert cfg["ml_region"] == [7, 8, 9]               # stages will consume indices, not the dict


def test_config_rejects_bad_backend(tmp_path):
    from fescape.config import load_config
    with pytest.raises(ValueError):
        load_config(_write(tmp_path, """
            topology: t.prmtop
            reactant: r.rst7
            product: p.rst7
            cvs: [{kind: distance, atoms: [[0, 1]], name: cv0}]
            engine: {mlip: schnet}
        """))
