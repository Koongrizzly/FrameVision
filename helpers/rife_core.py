
# -*- coding: utf-8 -*-
"""
rife_core.py — Zero-config bootstrap + device pick for RIFE.

- ensure_bootstrap(root): run on tab open or app start.
  - Ensure bundled models are extracted via model_assets.ensure_rife_models.
  - Pick device using ONNX Runtime providers if available.
  - Persist choices to presets/setsave/rife_preferences.json.
"""
from __future__ import annotations

try:
    from runtime.tool_preferences import tool_preferences
except ModuleNotFoundError:
    # Also support launching this helper directly from its own directory.
    import sys as _tool_pref_sys
    from pathlib import Path as _ToolPrefPath
    _tool_pref_sys.path.insert(0, str(_ToolPrefPath(__file__).resolve().parents[1]))
    from runtime.tool_preferences import tool_preferences

from pathlib import Path
import os

def ensure_bootstrap(root: Path | str):
    root = Path(root).resolve()
    # Extract bundled models on first run
    try:
        from helpers.model_assets import ensure_rife_models
        mdir = ensure_rife_models(root)
    except Exception:
        mdir = None

    # Persist portable tool preferences (UI side).
    try:
        s = tool_preferences('rife')
        if mdir and str(mdir):
            if s.value("rife/models_dir", "", str) in ("", None):
                s.setValue("rife/models_dir", str(mdir))
    except Exception:
        pass

    # Device pick via ONNX Runtime if present
    label = "CPU"
    try:
        import onnxruntime as ort
        providers = list(ort.get_available_providers())
        if "CUDAExecutionProvider" in providers:
            label = "CUDA"
        elif "DmlExecutionProvider" in providers:
            label = "DirectML"
        else:
            label = "CPU"
    except Exception:
        label = "CPU"

    try:
        s = tool_preferences('rife')
        if s.value("rife/device_label", "", str) in ("", None):
            s.setValue("rife/device_label", label)
    except Exception:
        pass

    return {"models_dir": str(mdir) if mdir else "", "device": label}
