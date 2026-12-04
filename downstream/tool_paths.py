"""Resolve external CLI tools from env vars or PATH (no hard-coded install paths)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional


def find_executable(
    name: str,
    *,
    env_var: Optional[str] = None,
) -> Optional[Path]:
    """Return path to an executable: ``$ENV_VAR`` first, then ``shutil.which(name)``."""
    if env_var:
        raw = os.environ.get(env_var)
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p
    found = shutil.which(name)
    return Path(found) if found else None


def require_executable(name: str, *, env_var: Optional[str] = None) -> Path:
    p = find_executable(name, env_var=env_var)
    if p is None:
        hint = f" or set {env_var}" if env_var else ""
        raise FileNotFoundError(
            f"Could not find {name!r} on PATH{hint}. "
            "Install it and ensure it is executable."
        )
    return p