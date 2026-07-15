"""FEScout — Free Energy Surface Calculation via string Optimization, Umbrella sampling, and TS validation.

Two MD-ready endpoint structures -> MM minimize / equilibrate / restraint-release -> ML/MM swarm-string
FES (via the swarmfes library). Stage-orchestration design adapted from mdflow. See docs/DESIGN.md.
"""
from __future__ import annotations

__version__ = "0.1.0"

from .config import load_config
from .pipeline import run_pipeline, status, STAGES

__all__ = ["load_config", "run_pipeline", "status", "STAGES", "__version__"]
