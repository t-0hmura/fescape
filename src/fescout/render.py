"""Atomic file writes + Jinja rendering (mdflow pattern: tmp + rename, never half-written on SIGINT)."""
from __future__ import annotations

import os
from pathlib import Path


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def render(template: str, **ctx) -> str:
    from jinja2 import Template
    return Template(template).render(**ctx)
