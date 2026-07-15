"""UMA (fairchem-core) as an ASE calculator for openmm-ml's per-step PythonForce path.

openmm-ml ships an ``'ase'`` MLPotential that wraps any ASE calculator in a per-step ``PythonForce``
callback (it sets the ML-region positions in Angstrom, sets the cell from the periodic box, calls
``get_potential_energy``/``get_forces`` and converts eV -> kJ/mol, eV/Ang -> kJ/mol/nm, zero-filling
forces outside the ML region). UMA is consumable as an ASE calculator (fairchem ``FAIRChemCalculator``),
so it runs through the SAME mechanism as MACE — no TorchScript, no openmm-torch, no NNPOps. The engine
passes the calculator we build here to ``MLPotential('ase', calculator=..., info={'charge','spin'})``;
``FAIRChemCalculator`` reads charge/spin from ``atoms.info`` each step.
"""
from __future__ import annotations


def build_uma_ase_calculator(model: str = "uma-s-1p1", precision: str = "fp32",
                             device: str = "auto", task: str = "omol"):
    """Return a fairchem FAIRChemCalculator (an ASE calculator) for the UMA model."""
    try:
        import torch
        from fairchem.core import pretrained_mlip, FAIRChemCalculator
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "UMA backend needs fairchem-core: `pip install fairchem-core` (plus a Hugging Face token for "
            "the UMA weights). The MACE backend needs no extra install. Missing: " + str(exc)
        ) from exc

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    kwargs = {"device": dev}
    if precision == "fp64":
        try:
            from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
            kwargs["inference_settings"] = InferenceSettings(base_precision_dtype="float64")
        except Exception:
            import warnings
            warnings.warn("fairchem InferenceSettings(float64) unavailable; UMA runs at fp32 "
                          "(the MM integration precision is set separately by engine.precision).")
    predictor = pretrained_mlip.get_predict_unit(model, **kwargs)
    return FAIRChemCalculator(predictor, task_name=str(task))
