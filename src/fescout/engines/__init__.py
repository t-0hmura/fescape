"""MD engines for swarmfes.

`base.MDEngine` is the interface the SMwST/FES code targets. `mock.MockEngine` is a GPU-free analytic
engine for tests. `openmm_nnpmm.OpenMMEngine` is the production OpenMM NNP/MM backend (imported lazily
so this subpackage is importable without OpenMM installed).
"""
from __future__ import annotations

from .base import MDEngine

__all__ = ["MDEngine"]
