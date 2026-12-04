#!/usr/bin/env python3
"""Launch EquiBind multiligand_inference with Python 3.11 compatibility shims."""

from __future__ import annotations

import collections
import collections.abc
import runpy
import sys
from pathlib import Path

if not hasattr(collections, "MutableMapping"):
    collections.MutableMapping = collections.abc.MutableMapping

import types

class _NoOpSummaryWriter:
    def __init__(self, *args, **kwargs):
        pass

    def add_scalar(self, *args, **kwargs):
        return None

    def close(self):
        return None


_tb = types.ModuleType("torch.utils.tensorboard")
_tb.SummaryWriter = _NoOpSummaryWriter
sys.modules.setdefault("torch.utils.tensorboard", _tb)
for _optional in ("ot",):
    sys.modules.setdefault(_optional, types.ModuleType(_optional))

try:
    from rdkit import Chem

    if not hasattr(Chem.SDWriter, "__enter__"):

        def _sdwriter_enter(self):
            return self

        def _sdwriter_exit(self, exc_type, exc, tb):
            self.close()
            return False

        Chem.SDWriter.__enter__ = _sdwriter_enter
        Chem.SDWriter.__exit__ = _sdwriter_exit
except Exception:
    pass

_root = __import__("os").environ.get("EQUIBIND_ROOT")
if not _root:
    raise SystemExit("Set EQUIBIND_ROOT to your EquiBind clone (optional external baseline).")
EQUIBIND_ROOT = Path(_root)
script = EQUIBIND_ROOT / "multiligand_inference.py"
if not script.is_file():
    raise SystemExit(f"EquiBind script not found: {script}")

sys.path.insert(0, str(EQUIBIND_ROOT))
sys.argv = [str(script), *sys.argv[1:]]
runpy.run_path(str(script), run_name="__main__")
