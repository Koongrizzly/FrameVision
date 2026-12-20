"""remove_hide.py

FrameVision helper: UI tool to remove (delete) model packs/environments and manage hide/unhide flags.

Design goals:
- Safe to iterate: lives separate from Optional Installs.
- Works standalone: `python helpers/remove_hide.py`.
- Uses a registry (single source of truth) for paths + shared-env rules.

Notes:
- Paths in the registry are *app-root relative* (they start with '/'). They are NOT treated as OS root.
  Example: '/models/wan22/' resolves to '<app_root>/models/wan22/'.
- Shared env groups:
  - Lens and Z-image entries share '/environments/.images_models'
  - Qwen 2511 & Qwen 2512 do not use a Python env; keep their model folders separate from the shared Qwen sd-cli bin.

This file does NOT yet enforce hiding inside the rest of the app. It only stores hide flags
and provides UI to toggle them (plus a global "Show hidden" toggle for this manager UI).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import glob
import tempfile
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets


# -------------------------
# Registry
# -------------------------

@dataclass
class Entry:
    id: str
    title: str
    env_paths: List[str] = field(default_factory=list)
    model_paths: List[str] = field(default_factory=list)
    repo_paths: List[str] = field(default_factory=list)
    helper_paths: List[str] = field(default_factory=list)
    # Optional subpaths that belong to another entry and should be ignored when
    # calculating size/status or deleting this entry.
    exclude_paths: List[str] = field(default_factory=list)
    # Some packs are auto-hidden/always-present and shouldn't expose hide/unhide.
    can_hide: bool = True
    shared_env_group: Optional[str] = None
    shared_env_path: Optional[str] = None  # app-relative
    shared_helper_note: Optional[str] = None
    can_remove: bool = True  # hide-only entries retain shared/unaudited assets


def build_registry() -> List[Entry]:
    return [
        Entry(
            id="ostris_lora_trainer",
            title="Ostris AI Toolkit / LoRA Trainer",
            env_paths=["/environments/.ostris/"],
            model_paths=["/models/ostris/"],
            repo_paths=[],
            helper_paths=[],
            shared_helper_note=(
                "Deletes the dedicated training environment and AI Toolkit repository/model folder. "
                "The FrameVision LoRA Trainer helper and installer are kept so the backend can be reinstalled later."
            ),
        ),
        Entry(
            id="ltx25_fp16",
            title="LTX 2.5 Full FP16 / BF16",
            env_paths=["/environments/ltx25/"],
            model_paths=["/models/ltx-2.5/"],
            repo_paths=[],
            helper_paths=[],
            exclude_paths=["/models/ltx-2.5/msr/"],
            shared_helper_note=(
                "Deletes the native LTX 2.5 environment, repo and BF16 model files. "
                "The Licon MSR add-on folder is preserved and can be removed separately. "
                "The helper and unified installer are kept for reinstall."
            ),
        ),
        Entry(
            id="ltx25_convrot",
            title="LTX 2.5 ConvRot (W4A8 / INT4)",
            env_paths=["/environments/ltx25_convrot/"],
            model_paths=["/models/ltx_2_5_convrot/"],
            repo_paths=[],
            helper_paths=[],
            shared_helper_note=(
                "W4A8 and INT4 share this environment/model tree and isolated ComfyUI backend. "
                "Deleting this entry removes both ConvRot variants that are present, but keeps the LTX helper and installer."
            ),
        ),
        Entry(
            id="ltx25_msr",
            title="LTX 2.5 Licon MSR addon",
            env_paths=[],
            model_paths=["/models/ltx-2.5/msr/"],
            repo_paths=[],
            helper_paths=[],
            shared_helper_note=(
                "Removes only the Licon Multiple-Subject-Reference add-on. It does not remove the base LTX 2.5 environment or models."
            ),
        ),
        Entry(
            id="wan22",
            title="WAN 2.2",
            env_paths=["/.wan_venv/"],
            model_paths=["/models/wan22/"],
            repo_paths=[],
            helper_paths=["/helpers/wan22.py"],
            exclude_paths=["/models/wan22/wan_turbo/"],
            shared_env_group="wan22_shared",
            shared_env_path="/.wan_venv/",
            shared_helper_note="Shares the WAN env with WAN 2.2 Turbo. The env is only removed after both WAN entries are removed.",
        ),
        Entry(
            id="wan22_turbo",
            title="WAN 2.2 Turbo 5B",
            env_paths=["/.wan_venv/"],
            model_paths=["/models/wan22/wan_turbo/Wan2.2-TI2V-5B-Turbo/"],
            repo_paths=["/models/wan22/wan_turbo/Wan2.2-TI2V-5B-Turbo-main/"],
            helper_paths=["/helpers/wan22_turbo_vramlab_cli.py"],
            shared_env_group="wan22_shared",
            shared_env_path="/.wan_venv/",
            shared_helper_note="Shares the WAN env with WAN 2.2. The env is only removed after both WAN entries are removed.",
        ),
        Entry(
            id="hunyuan15",
            title="HunyuanVideo 1.5",
            env_paths=["/environments/.hunyuan15_official/"],
            model_paths=["/models/hunyuanvideo-community_HunyuanVideo*.*"],
            helper_paths=["/helpers/hunyuan15.py"],
        ),
        Entry(
            id="bernini_r_1p3b",
            title="Bernini-R 1.3B",
            env_paths=["/environments/.bernini_r/"],
            model_paths=["/models/bernini_r_1p3b/"],
            helper_paths=["/helpers/bernini_small.py"],
            shared_helper_note=(
                "Hide only removes the Bernini-R 1.3B selection from the WAN/Video engine selector. "
                "Delete removes the Bernini env, repo/model folder, and helper file."
            ),
        ),
        Entry(
            id="hiar",
            title="HiAR WAN 2.1 long format video",
            env_paths=["/environments/.hiar/"],
            model_paths=["/models/hiar/"],
            helper_paths=["/helpers/hiar.py"],
        ),
        Entry(
            id="ltx23",
            title="LTX 2.3",
            env_paths=["/environments/.ltx23/"],
            model_paths=["/models/ltx23/"],
            helper_paths=[
                "/helpers/ltx23_vram_lab_cli.py",
                "/helpers/ltx23_ui.py",
            ],
        ),
        Entry(
            id="ace_step_15",
            title="Ace Step 1.5 Music creation",
            env_paths=["/environments/.ace_15/"],
            model_paths=["/models/ace_step_15/"],
            repo_paths=["/models/ace_step_15/repo/ACE-Step-1.5/"],
            helper_paths=[],
        ),

        Entry(
            id="sdxl_txt2img",
            title="SDXL Text-to-Image",
            model_paths=["/models/sdxl/"],
            helper_paths=["/helpers/txt2img.py"],
            shared_helper_note="Hiding removes only SD15/SDXL from Images. The shared legacy GUI is retained.",
        ),
        Entry(
            id="sdxl_inpaint",
            title="SDXL Inpaint",
            env_paths=["/environments/.sdxl_inpaint/"],
            model_paths=["/models/inpaint/"],
            helper_paths=["/helpers/sdxl_inpaint.py"],
        ),
        Entry(
            id="qwen_edit_2511_gguf",
            title="Qwen Edit 2511 GGUF",
            # Qwen GGUF generation uses a model-specific sd-cli build, not a private Python env.
            # Do not delete /.qwen2512/bin from here; it may be shared by 2511/2512.
            model_paths=["/models/qwen2511gguf/"],
            helper_paths=["/helpers/qwen2511.py"],
            shared_helper_note=(
                "Uses the shared Qwen sd-cli bin; this entry only removes the 2511 GGUF model files. "
                "Hiding removes only the GGUF entry from Images. Other image tools remain available."
            ),
        ),
        Entry(
            id="qwen_edit_2511_int4",
            title="Qwen Edit 2511 INT4 (Nunchaku)",
            env_paths=["/environments/.qwen2511_int/"],
            # Keep the Nunchaku source repo separate in size reporting and delete
            # it after the model/runtime assets.
            model_paths=["/models/qwen2511_int/"],
            repo_paths=["/models/qwen2511_int/repo/"],
            helper_paths=["/helpers/qwen2511_int.py"],
            exclude_paths=["/models/qwen2511_int/repo/"],
            shared_helper_note=(
                "Primarily for RTX 30XX and RTX 40XX cards. RTX 50XX cards should "
                "use the Qwen Edit 2511 GGUF backend. Hiding removes only the INT4 "
                "entry from Images; GGUF and other image tools remain available."
            ),
        ),
        Entry(
            id="qwen_image_2512",
            title="Qwen Image 2512",
            # Qwen GGUF generation uses a model-specific sd-cli build, not a private Python env.
            # Do not delete /.qwen2512/bin from here; it may be shared by 2511/2512.
            model_paths=["/models/Qwen-Image-2512 GGUF/"],
            helper_paths=["/helpers/qwen2512.py"],
            shared_helper_note="Uses the shared Qwen sd-cli bin; this entry only removes the 2512 model files.",
        ),
        # New Images dropdown entries. Hide/unhide is supported immediately.
        # Do not introduce destructive removal paths before the installers and
        # pending queue jobs have been reviewed. Ideogram's shared-env group
        # protects .images_models when deleting one of the older siblings.
        Entry(
            id="ideogram4_gguf",
            title="Ideogram 4",
            model_paths=["/models/ideogram4_gguf/", "/models/ideogram4/sdnq_uint4/"],
            helper_paths=["/helpers/ideogram4.py"],
            shared_env_group="image_models_shared",
            shared_env_path="/environments/.images_models/",
            shared_helper_note="Hide/unhide only for now. Shared environment protected.",
            can_remove=False,
        ),
        Entry(
            id="krea2",
            title="Krea 2 GGUF",
            model_paths=["/models/krea2/"],
            helper_paths=["/helpers/krea2.py"],
            shared_helper_note="Hide/unhide only for now; shared sd-cli is retained.",
            can_remove=False,
        ),
        Entry(
            id="boogu_image",
            title="Boogu Image (Create and Edit)",
            model_paths=["/models/boogu_image/"],
            helper_paths=["/helpers/boogu_ui.py"],
            shared_helper_note="Hide/unhide only for now; shared sd-cli is retained.",
            can_remove=False,
        ),
        Entry(
            id="mage_image",
            title="Mage Image",
            model_paths=["/models/mage_edit/Mage-Flow-Turbo/"],
            helper_paths=["/helpers/mage.py"],
            shared_helper_note="Hide/unhide only for now. Mage Edit shares the parent model directory and environment.",
            can_remove=False,
        ),
        Entry(
            id="qwen_image_21",
            title="Qwen Image 2.1 (Create and Edit)",
            helper_paths=["/helpers/qwen_image_2_1_sd_cpp_gui.py"],
            shared_helper_note="Hide/unhide only; shared model/runtime paths retained.",
            can_remove=False,
        ),
        Entry(
            id="hidream",
            title="HiDream (Create and Edit)",
            helper_paths=["/helpers/hidream_ui.py"],
            shared_helper_note="Hide/unhide only; shared model/runtime paths retained.",
            can_remove=False,
        ),
        Entry(
            id="mage_edit",
            title="Mage Edit",
            model_paths=["/models/mage_edit/Mage-Flow-Edit-Turbo/"],
            helper_paths=["/helpers/mage_edit.py"],
            shared_helper_note="Hide/unhide only; Mage Image shares the parent model directory and environment.",
            can_remove=False,
        ),
        Entry(
            id="minimax_h3_image",
            title="MiniMax H3 Image (Create and Edit)",
            model_paths=["/models/minimax_h3_image/"],
            helper_paths=["/helpers/h3_image_gui.py"],
            shared_helper_note="Hide/unhide only for now. The image runtime and shared encoder require a separate installation audit.",
            can_remove=False,
        ),
        Entry(
            id="lens_turbo_u4",
            title="Lens Turbo U4",
            env_paths=["/environments/.images_models/"],
            model_paths=["/models/lens/"],
            helper_paths=["/helpers/lens_turbo_u4_ui.py"],
            shared_env_group="image_models_shared",
            shared_env_path="/environments/.images_models/",
            shared_helper_note="Shared image-model env. It is only removed after all image_models_shared model folders are removed.",
        ),
        Entry(
            id="chroma",
            title="SPARK.Chroma Text to Image",
            env_paths=["/environments/.images_models/"],
            model_paths=["/models/chroma/"],
            helper_paths=["/helpers/chroma.py"],
            shared_env_group="image_models_shared",
            shared_env_path="/environments/.images_models/",
            shared_helper_note="Shared image-model env. It is only removed after all image_models_shared model folders are removed.",
        ),
        Entry(
            id="zimage_turbo_gguf",
            title="Z-image Turbo (GGUF)",
            env_paths=["/environments/.images_models/"],
            model_paths=["/models/Z-Image-Turbo GGUF/"],
            helper_paths=["/helpers/txt2img.py"],
            shared_env_group="image_models_shared",
            shared_env_path="/environments/.images_models/",
            shared_helper_note="Shared image-model env. It is only removed after all image_models_shared model folders are removed.",
        ),
        Entry(
            id="zimage_turbo_fp16",
            title="Z-image Turbo (FP16)",
            env_paths=["/environments/.images_models/"],
            model_paths=["/models/Z-Image-Turbo/"],
            helper_paths=["/helpers/txt2img.py"],
            shared_env_group="image_models_shared",
            shared_env_path="/environments/.images_models/",
            shared_helper_note="Shared image-model env. It is only removed after all image_models_shared model folders are removed.",
        ),
        Entry(
            id="firered_11_gguf",
            title="FireRed 1.1 Edit 20B GGUF",
            model_paths=["/models/FireRed-Image-Edit-1.1/"],
            helper_paths=["/helpers/firered.py"],
        ),
        Entry(
            id="flux_klein_4b",
            title="Flux Klein 4B GGUF",
            # Klein GGUF uses sd-cli and model files; no private Python env is required.
            model_paths=["/models/klein4b_gguf/"],
            helper_paths=["/helpers/flux_klein_editor_ui.py"],
            shared_helper_note="Uses sd-cli + GGUF model files; no private Klein Python env is removed.",
        ),
        Entry(
            id="flux_klein_9b",
            title="Flux Klein 9B GGUF",
            # Klein GGUF uses sd-cli and model files; no private Python env is required.
            model_paths=["/models/klein9b_gguf/"],
            helper_paths=["/helpers/flux_klein_editor_ui.py"],
            shared_helper_note="Uses sd-cli + GGUF model files; no private Klein Python env is removed.",
        ),
        Entry(
            id="seedvr2",
            title="SEEDVR2",
            env_paths=["/environments/.seedvr2/"],
            model_paths=["/models/SEEDVR2/"],
            repo_paths=["/presets/extra_env/seedvr2_src/"],
            helper_paths=["/helpers/seedvr2_runner.py", "/helpers/upsc.py"],
        ),

        Entry(
            id="auk",
            title="AuK-Flash Text to Speech / Audio Studio",
            env_paths=["/environments/.auk/"],
            model_paths=["/models/AuK/"],
            repo_paths=[],
            helper_paths=["/helpers/auk_helper.py"],
            shared_helper_note=("Removes the dedicated AuK environment, checkpoints and source repository. "
                                "Keeps the helper, installer, saved settings and generated audio for later reuse."),
        ),
        Entry(
            id="qwentts",
            title="Qwen3 TTS",
            env_paths=["/environments/.qwen3tts/"],
            model_paths=["/models/qwen3tts/", "/models/Qwen3-TTS*"],
            helper_paths=["/helpers/qwentts_ui.py"],
        ),
        Entry(
            id="dotstts",
            title="dots.tts Text to Speech",
            env_paths=["/environments/.dots_tts/"],
            model_paths=["/models/dots_tts/"],
            repo_paths=["/models/dots_tts/repo/"],
            helper_paths=["/helpers/dotstts.py"],
        ),
        Entry(
            id="whisper",
            title="Whisper Lab",
            env_paths=["/environments/.whisper/"],
            model_paths=["/models/faster_whisper/"],
            helper_paths=["/helpers/whisper.py"],
        ),
        Entry(
            id="gfpgan",
            title="GFPGAN (face upscale)",
            # GFPGAN stores its Python env inside the model folder.
            # Keeping these split avoids double-counting size-on-disk and makes status clearer.
            env_paths=["/models/gfpgan/.GFPGAN/"],
            model_paths=["/models/gfpgan/"],
            helper_paths=[],
            can_hide=False,
        ),
    ]


# -------------------------
# State (hide flags)
# -------------------------

DEFAULT_STATE = {
    "hidden_ids": [],
    "show_hidden_in_manager": False,
}


def _safe_mkdir(p: str) -> None:
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        pass


def get_state_path(app_name: str = "FrameVision") -> str:
    """Keep preferences local to this FrameVision installation."""
    base = os.path.join(guess_app_root(), "presets", "setsave")
    return os.path.join(base, "remove_hide_state.json")


def load_state(state_path: str) -> Dict:
    if not os.path.exists(state_path):
        return dict(DEFAULT_STATE)
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return dict(DEFAULT_STATE)
        out = dict(DEFAULT_STATE)
        out.update(data)
        if not isinstance(out.get("hidden_ids"), list):
            out["hidden_ids"] = []

        # Older builds used qwen_edit_2511 for the complete Qwen editor pane.
        # It now means only the GGUF backend selector. Migrate the flag so
        # FrameVision no longer hides the outer tab that also contains Flux,
        # HiDream and FireRed.
        hidden_ids = set(str(value) for value in out.get("hidden_ids", []))
        original_ids = set(hidden_ids)
        for old, new in {
            "ideogram4": "ideogram4_gguf",
            "krea2_gguf": "krea2",
            "boogu": "boogu_image",
            "mage": "mage_image",
            "qwen_image_2_1": "qwen_image_21",
            **{key: "hidream" for key in ("hidream_edit", "hidream_edit_base", "hidream_edit_dev", "hidream_edit_dev_2604_bf16", "hidream_edit_both", "hidream_edit_base_fp8", "hidream_edit_dev_fp8", "hidream_edit_both_fp8", "hidream_edit_all")},
        }.items():
            if old in hidden_ids:
                hidden_ids.discard(old)
                hidden_ids.add(new)
        if "qwen_edit_2511" in hidden_ids:
            hidden_ids.discard("qwen_edit_2511")
            hidden_ids.add("qwen_edit_2511_gguf")
        if hidden_ids != original_ids:
            out["hidden_ids"] = sorted(hidden_ids)
            try:
                save_state(state_path, out)
            except Exception:
                pass
        return out
    except Exception:
        return dict(DEFAULT_STATE)


# Runtime visibility is immutable until the next process start. The manager
# continues to read/write the editable state independently.
_runtime_hidden_snapshot = None

def runtime_hidden_ids() -> frozenset[str]:
    global _runtime_hidden_snapshot
    if _runtime_hidden_snapshot is None:
        state = load_state(get_state_path())
        _runtime_hidden_snapshot = frozenset(str(x) for x in state.get("hidden_ids", []))
    return _runtime_hidden_snapshot


def save_state(state_path: str, state: Dict) -> bool:
    tmp = None
    try:
        folder = os.path.dirname(os.path.abspath(state_path))
        os.makedirs(folder, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder,
                                         prefix=".remove_hide_", suffix=".tmp", delete=False) as f:
            tmp = f.name
            json.dump(state, f, indent=2)
            f.flush()
        os.replace(tmp, state_path)
        return True
    except Exception:
        logging.getLogger(__name__).exception("Could not save hide preferences: %s", state_path)
        return False
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


# -------------------------
# Path resolution + checks
# -------------------------


def resolve_app_path(app_root: str, p: str) -> str:
    """Resolve an app-relative path spec to an absolute filesystem path."""
    if not p:
        return p
    # Treat leading slashes as app-root relative (not OS root)
    if p.startswith("/") or p.startswith("\\"):
        p = p.lstrip("/\\")
    return os.path.normpath(os.path.join(app_root, p))


def expand_specs(app_root: str, spec: str) -> List[str]:
    """Expand globs and return matching absolute paths."""
    abs_spec = resolve_app_path(app_root, spec)
    matches = glob.glob(abs_spec)
    if matches:
        return sorted(set(matches))
    # If no glob matches, return the literal path
    return [abs_spec]


def path_exists_any(paths: List[str]) -> bool:
    return any(os.path.exists(p) for p in paths)


def _path_has_non_excluded_content(base_path: str, exclude_paths: List[str]) -> bool:
    """True if base_path exists and contains anything outside excluded descendants."""
    if not base_path or not os.path.exists(base_path):
        return False

    base_n = _norm_path(base_path)
    excludes: List[str] = []
    for ep in exclude_paths or []:
        if not ep:
            continue
        en = _norm_path(ep)
        if en == base_n or en.startswith(base_n + os.sep):
            excludes.append(en)

    def is_excluded(path: str) -> bool:
        pn = _norm_path(path)
        return any(pn == ex or pn.startswith(ex + os.sep) for ex in excludes)

    try:
        if os.path.isfile(base_path) or os.path.islink(base_path):
            return not is_excluded(base_path)
    except Exception:
        return False

    try:
        with os.scandir(base_path) as it:
            for entry in it:
                try:
                    if is_excluded(entry.path):
                        continue
                    if entry.is_symlink():
                        return True
                    if entry.is_file(follow_symlinks=False):
                        return True
                    if entry.is_dir(follow_symlinks=False):
                        if _path_has_non_excluded_content(entry.path, excludes):
                            return True
                except Exception:
                    pass
    except Exception:
        return False
    return False


def path_exists_any_excluding(paths: List[str], exclude_paths: List[str]) -> bool:
    return any(_path_has_non_excluded_content(p, exclude_paths) for p in paths)


def entry_paths_resolved(app_root: str, e: Entry) -> Dict[str, List[str]]:
    envs = []
    for s in e.env_paths:
        envs.extend(expand_specs(app_root, s))
    models = []
    for s in e.model_paths:
        models.extend(expand_specs(app_root, s))
    repos = []
    for s in e.repo_paths:
        repos.extend(expand_specs(app_root, s))
    helpers = [resolve_app_path(app_root, s) for s in e.helper_paths]
    shared_env = [resolve_app_path(app_root, e.shared_env_path)] if e.shared_env_path else []
    excludes = [resolve_app_path(app_root, s) for s in getattr(e, "exclude_paths", [])]

    # Deduplicate while preserving order
    def dedup(lst: List[str]) -> List[str]:
        seen = set()
        out = []
        for x in lst:
            if x not in seen:
                out.append(x)
                seen.add(x)
        return out

    return {
        "envs": dedup(envs),
        "models": dedup(models),
        "repos": dedup(repos),
        "helpers": dedup(helpers),
        "shared_env": dedup(shared_env),
        "excludes": dedup(excludes),
    }


# -------------------------
# Size on disk helpers
# -------------------------


def _format_bytes(num_bytes: int) -> str:
    try:
        n = float(max(0, int(num_bytes)))
    except Exception:
        return "0 B"

    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    i = 0
    while n >= 1024.0 and i < len(units) - 1:
        n /= 1024.0
        i += 1
    if i == 0:
        return f"{int(n)} {units[i]}"
    return f"{n:.1f} {units[i]}"


def _path_size_bytes(p: str) -> int:
    """Return total size on disk for a file/folder path.

    - Includes subfolders.
    - Skips symlinks.
    - Ignores unreadable files.
    """
    if not p or not os.path.exists(p):
        return 0

    # File
    try:
        if os.path.isfile(p) and not os.path.islink(p):
            return int(os.path.getsize(p))
    except Exception:
        return 0

    # Directory
    total = 0

    def walk_dir(root: str) -> None:
        nonlocal total
        try:
            with os.scandir(root) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            walk_dir(entry.path)
                        else:
                            try:
                                total += int(entry.stat(follow_symlinks=False).st_size)
                            except Exception:
                                pass
                    except Exception:
                        pass
        except Exception:
            pass

    try:
        if os.path.isdir(p) and not os.path.islink(p):
            walk_dir(p)
    except Exception:
        pass

    return int(total)


def _norm_path(p: str) -> str:
    try:
        return os.path.normcase(os.path.abspath(os.path.normpath(p)))
    except Exception:
        return os.path.normcase(os.path.normpath(p or ""))


def _is_within(child: str, parent: str) -> bool:
    """True if child is parent or inside parent."""
    c = _norm_path(child)
    p = _norm_path(parent)
    if not c or not p:
        return False
    if c == p:
        return True
    return c.startswith(p + os.sep)


def _path_size_bytes_excluding(base_path: str, exclude_paths: List[str]) -> int:
    """Like _path_size_bytes, but skips any subfolders/files under exclude_paths.

    Important: Only excludes paths that are *inside* base_path (never excludes a parent).
    """
    if not base_path or not os.path.exists(base_path):
        return 0

    base_n = _norm_path(base_path)
    excludes = []
    for ep in exclude_paths or []:
        if not ep:
            continue
        en = _norm_path(ep)
        # Only exclude descendants of the base path (not parents).
        if en != base_n and en.startswith(base_n + os.sep):
            excludes.append(en)

    if not excludes:
        return _path_size_bytes(base_path)

    # File
    try:
        if os.path.isfile(base_path) and not os.path.islink(base_path):
            # Only excluded if the file itself is under an excluded prefix
            bn = base_n
            if any(bn == ex or bn.startswith(ex + os.sep) for ex in excludes):
                return 0
            return int(os.path.getsize(base_path))
    except Exception:
        return 0

    # Directory
    total = 0

    def is_excluded(path: str) -> bool:
        pn = _norm_path(path)
        return any(pn == ex or pn.startswith(ex + os.sep) for ex in excludes)

    def walk_dir(root: str) -> None:
        nonlocal total
        if is_excluded(root):
            return
        try:
            with os.scandir(root) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if not is_excluded(entry.path):
                                walk_dir(entry.path)
                        else:
                            if is_excluded(entry.path):
                                continue
                            try:
                                total += int(entry.stat(follow_symlinks=False).st_size)
                            except Exception:
                                pass
                    except Exception:
                        pass
        except Exception:
            pass

    try:
        if os.path.isdir(base_path) and not os.path.islink(base_path):
            walk_dir(base_path)
    except Exception:
        pass

    return int(total)



def installed_status(app_root: str, e: Entry) -> Tuple[bool, bool, bool]:
    """Return (env_ok, models_ok, repos_ok)."""
    r = entry_paths_resolved(app_root, e)
    excludes = r.get("excludes", [])
    env_ok = path_exists_any(r["envs"]) if r["envs"] else False
    models_ok = path_exists_any_excluding(r["models"], excludes) if r["models"] else False
    repos_ok = path_exists_any_excluding(r["repos"], excludes) if r["repos"] else False
    return env_ok, models_ok, repos_ok


def is_installed(app_root: str, e: Entry) -> bool:
    env_ok, models_ok, repos_ok = installed_status(app_root, e)
    return env_ok or models_ok or repos_ok


def siblings_in_group(registry: List[Entry], group_id: str, exclude_id: str) -> List[Entry]:
    return [x for x in registry if x.shared_env_group == group_id and x.id != exclude_id]


def entry_has_non_shared_install(app_root: str, e: Entry) -> bool:
    """Return True when an entry still has its own model/repo assets installed.

    Shared environments are intentionally ignored here. Otherwise a shared env would
    make every sibling look installed forever, preventing the env from being removed
    after the last model in the group is deleted.
    """
    r = entry_paths_resolved(app_root, e)
    excludes = r.get("excludes", [])
    return path_exists_any_excluding(r.get("models", []), excludes) or path_exists_any_excluding(r.get("repos", []), excludes)


# -------------------------
# Delete operations
# -------------------------


def _is_helpers_path(app_root: str, p: str) -> bool:
    """Protect everything inside the app's /helpers folder from deletion."""
    try:
        helpers_root = resolve_app_path(app_root, "/helpers/")
        return _is_within(p, helpers_root)
    except Exception:
        return False


def remove_path(p: str) -> Tuple[bool, str]:
    """Attempt to delete file/folder at p."""
    if not os.path.exists(p):
        return True, f"Already missing: {p}"
    try:
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=False)
        else:
            os.remove(p)
        return True, f"Deleted: {p}"
    except Exception as ex:
        return False, f"Failed: {p} ({ex})"


def remove_path_excluding(p: str, exclude_paths: List[str]) -> Tuple[bool, str]:
    """Delete a path while preserving excluded descendants.

    Used for parent folders like /models/wan22 when a nested child such as
    /models/wan22/wan_turbo belongs to a separate entry.
    """
    if not os.path.exists(p):
        return True, f"Already missing: {p}"

    base_n = _norm_path(p)
    excludes = []
    for ep in exclude_paths or []:
        if not ep:
            continue
        en = _norm_path(ep)
        if en == base_n or en.startswith(base_n + os.sep):
            excludes.append(en)

    if not excludes:
        return remove_path(p)

    def is_excluded(path: str) -> bool:
        pn = _norm_path(path)
        return any(pn == ex or pn.startswith(ex + os.sep) for ex in excludes)

    try:
        if os.path.isfile(p) or os.path.islink(p):
            if is_excluded(p):
                return True, f"Skipped excluded path: {p}"
            return remove_path(p)

        kept = []
        with os.scandir(p) as it:
            for entry in it:
                child = entry.path
                if is_excluded(child):
                    kept.append(child)
                    continue
                if entry.is_dir(follow_symlinks=False) and not entry.is_symlink():
                    shutil.rmtree(child, ignore_errors=False)
                else:
                    os.remove(child)

        # remove now-empty directories up the tree only when safe
        try:
            if not any(True for _ in os.scandir(p)):
                os.rmdir(p)
                return True, f"Deleted: {p}"
        except Exception:
            pass
        if kept:
            return True, f"Deleted contents of: {p} (kept excluded subpaths: {', '.join(kept)})"
        return True, f"Deleted contents of: {p}"
    except Exception as ex:
        return False, f"Failed: {p} ({ex})"


def remove_entry(app_root: str, registry: List[Entry], e: Entry) -> List[Tuple[bool, str]]:
    """Delete models/repos/envs for an entry. Honors shared-env groups."""
    if not getattr(e, "can_remove", True):
        return [(False, "This entry currently supports Hide/Unhide only.")]
    results: List[Tuple[bool, str]] = []
    r = entry_paths_resolved(app_root, e)
    excludes = r.get("excludes", [])

    # 1) Remove models and repos (always safe). When a parent path contains
    # another entry's nested folders, preserve those excluded descendants.
    for p in r["models"]:
        if _is_helpers_path(app_root, p):
            results.append((True, f"Skipped protected helpers path: {p}"))
            continue
        ok, msg = remove_path_excluding(p, excludes)
        results.append((ok, msg))
    for p in r["repos"]:
        if _is_helpers_path(app_root, p):
            results.append((True, f"Skipped protected helpers path: {p}"))
            continue
        ok, msg = remove_path_excluding(p, excludes)
        results.append((ok, msg))

    # 2) Remove envs with shared rules
    # Some entries list env_paths directly; if shared group exists, only remove shared env when no sibling remains installed.
    if e.shared_env_group and e.shared_env_path:
        sibs = siblings_in_group(registry, e.shared_env_group, e.id)
        # Only keep a shared env when another model/repo in the same group still exists.
        # Do not count the shared env itself as proof that a sibling is installed.
        # For Z-image this means the env is removed only after both GGUF and FP16
        # model folders are gone.
        sib_installed = any(entry_has_non_shared_install(app_root, s) for s in sibs)
        shared_env_abs = resolve_app_path(app_root, e.shared_env_path)
        if sib_installed:
            results.append((True, f"Skipped shared env (still needed by another model): {shared_env_abs}"))
        else:
            if _is_helpers_path(app_root, shared_env_abs):
                results.append((True, f"Skipped protected helpers path: {shared_env_abs}"))
            else:
                ok, msg = remove_path(shared_env_abs)
                results.append((ok, msg))

        # If env_paths include the same shared env, skip individual deletions to avoid duplicates
        # (Still okay if we try again; but keep output tidy.)
        env_abs_set = set([shared_env_abs])
        for p in r["envs"]:
            if p in env_abs_set:
                continue
            if _is_helpers_path(app_root, p):
                results.append((True, f"Skipped protected helpers path: {p}"))
                continue
            ok, msg = remove_path(p)
            results.append((ok, msg))
    else:
        for p in r["envs"]:
            if _is_helpers_path(app_root, p):
                results.append((True, f"Skipped protected helpers path: {p}"))
                continue
            ok, msg = remove_path(p)
            results.append((ok, msg))

    return results


def _prepare_live_widgets_for_entry_removal(entry_id: str) -> None:
    """Allow open tool panes to release model processes before files are deleted."""
    try:
        app = QtWidgets.QApplication.instance()
        if app is None:
            return
        called = set()
        for widget in app.allWidgets():
            fn = getattr(widget, "prepare_optional_entry_removal", None)
            if not callable(fn):
                continue
            key = id(fn)
            if key in called:
                continue
            called.add(key)
            try:
                fn(str(entry_id))
            except Exception:
                pass
        try:
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
        except Exception:
            pass
    except Exception:
        pass


# -------------------------
# UI components
# -------------------------


class _SizeSignals(QtCore.QObject):
    done = QtCore.Signal(str)


class _SizeOnDiskJob(QtCore.QRunnable):
    """Background job to compute environment, model and repository size."""

    def __init__(self, app_root: str, entry: Entry):
        super().__init__()
        self.app_root = app_root
        self.entry = entry
        self.signals = _SizeSignals()

    def run(self) -> None:
        try:
            r = entry_paths_resolved(self.app_root, self.entry)
            env_paths = [p for p in r.get("envs", []) if os.path.exists(p)]
            model_paths = [p for p in r.get("models", []) if os.path.exists(p)]
            repo_paths = [p for p in r.get("repos", []) if os.path.exists(p)]
            excludes = [p for p in r.get("excludes", []) if p]

            # Keep each category separate without double counting nested roots.
            env_bytes = sum(
                _path_size_bytes_excluding(p, model_paths + repo_paths + excludes)
                for p in env_paths
            )
            model_bytes = sum(
                _path_size_bytes_excluding(p, env_paths + repo_paths + excludes)
                for p in model_paths
            )
            repo_bytes = sum(
                _path_size_bytes_excluding(p, env_paths + model_paths)
                for p in repo_paths
            )

            # Each category excludes nested roots belonging to the other
            # categories, so their sum is the true union size while still
            # respecting entry-specific excludes.
            total = env_bytes + model_bytes + repo_bytes

            # Human-friendly summary. Keep it short (UI width varies).
            parts = []
            parts.append(f"Env: {_format_bytes(env_bytes)}" if env_paths else "Env: —")
            parts.append(f"Models: {_format_bytes(model_bytes)}" if model_paths else "Models: —")
            parts.append(f"Repo: {_format_bytes(repo_bytes)}" if repo_paths else "Repo: —")
            parts.append(f"Total: {_format_bytes(total)}")
            self.signals.done.emit(" | ".join(parts))
        except Exception:
            # Fail silently but show something useful.
            self.signals.done.emit("Size check failed")

class EntryCard(QtWidgets.QFrame):
    def __init__(self, parent: QtWidgets.QWidget, app_root: str, registry: List[Entry], entry: Entry, state: Dict, state_path: str):
        super().__init__(parent)
        self.app_root = app_root
        self.registry = registry
        self.entry = entry
        self.state = state
        self.state_path = state_path

        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setFrameShadow(QtWidgets.QFrame.Raised)

        self.title_lbl = QtWidgets.QLabel(entry.title)
        f = self.title_lbl.font()
        f.setPointSize(max(10, f.pointSize() + 1))
        f.setBold(True)
        self.title_lbl.setFont(f)

        self.badge = QtWidgets.QLabel("")
        self.badge.setAlignment(QtCore.Qt.AlignCenter)
        self.badge.setMinimumWidth(120)
        self.badge.setStyleSheet("QLabel { padding: 4px 8px; border-radius: 8px; }")

        self.paths_lbl = QtWidgets.QLabel("")
        self.paths_lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.paths_lbl.setWordWrap(True)

        self.btn_remove = QtWidgets.QPushButton("Delete")
        self.btn_size = QtWidgets.QPushButton("Size on disk")
        self.size_lbl = QtWidgets.QLabel("")
        self.size_lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.size_lbl.setMinimumWidth(240)
        self.btn_hide = QtWidgets.QPushButton("Hide")
        self.btn_unhide = QtWidgets.QPushButton("Unhide")

        self.btn_remove.clicked.connect(self.on_remove)
        self.btn_size.clicked.connect(self.on_size)
        self.btn_hide.clicked.connect(self.on_hide)
        self.btn_unhide.clicked.connect(self.on_unhide)

        btns = QtWidgets.QHBoxLayout()
        btns.addWidget(self.btn_remove)
        btns.addWidget(self.btn_size)
        btns.addWidget(self.size_lbl)
        btns.addStretch(1)
        btns.addWidget(self.btn_hide)
        btns.addWidget(self.btn_unhide)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.title_lbl)
        top.addStretch(1)
        top.addWidget(self.badge)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.paths_lbl)
        lay.addLayout(btns)

        self.refresh()

    def on_size(self) -> None:
        # Lazy: only compute when clicked.
        self.btn_size.setEnabled(False)
        self.btn_size.setText("working...")
        self.size_lbl.setText("")

        job = _SizeOnDiskJob(self.app_root, self.entry)

        job.signals.done.connect(self._on_size_done, QtCore.Qt.ConnectionType.QueuedConnection)
        QtCore.QThreadPool.globalInstance().start(job)

    @QtCore.Slot(str)
    def _on_size_done(self, text: str) -> None:
        self.size_lbl.setText(text)
        self.btn_size.setText("Size on disk")
        self.btn_size.setEnabled(True)

    def is_hidden(self) -> bool:
        if not getattr(self.entry, "can_hide", True):
            return False
        return self.entry.id in set(self.state.get("hidden_ids", []))

    def set_hidden(self, hidden: bool) -> None:
        if not getattr(self.entry, "can_hide", True):
            return
        hidden_ids = set(self.state.get("hidden_ids", []))
        if hidden:
            hidden_ids.add(self.entry.id)
        else:
            hidden_ids.discard(self.entry.id)
        previous = self.state.get("hidden_ids", [])
        self.state["hidden_ids"] = sorted(hidden_ids)
        if not save_state(self.state_path, self.state):
            self.state["hidden_ids"] = previous
            QtWidgets.QMessageBox.warning(self, "Save failed", "Could not save hidden model preferences.")

    def refresh(self) -> None:
        env_ok, models_ok, repos_ok = installed_status(self.app_root, self.entry)
        self._installed = bool(env_ok or models_ok or repos_ok)

        status_parts = []
        if env_ok:
            status_parts.append("Env")
        if models_ok:
            status_parts.append("Models")
        if repos_ok:
            status_parts.append("Repo")

        installed = bool(status_parts)
        if installed:
            base = "Installed (" + ", ".join(status_parts) + ")"
        else:
            base = "Not installed"
        self._base_status = base

        # Simple color badges (avoid hardcoding theme colors; just use neutral styles)
        if installed:
            self.badge.setStyleSheet("QLabel { padding: 4px 8px; border-radius: 8px; border: 1px solid palette(mid); }")
        else:
            self.badge.setStyleSheet("QLabel { padding: 4px 8px; border-radius: 8px; border: 1px dashed palette(mid); }")

        r = entry_paths_resolved(self.app_root, self.entry)

        def fmt_list(label: str, items: List[str]) -> str:
            if not items:
                return ""
            return label + "\n" + "\n".join(["  - " + x for x in items])

        blocks = []
        if self.entry.env_paths:
            blocks.append(fmt_list("Env paths:", r["envs"]))
        if self.entry.model_paths:
            blocks.append(fmt_list("Model paths:", r["models"]))
        if self.entry.repo_paths:
            blocks.append(fmt_list("Repo paths:", r["repos"]))
        if self.entry.helper_paths:
            blocks.append(fmt_list("Helper refs:", r["helpers"]))
        if self.entry.shared_env_group and self.entry.shared_env_path:
            blocks.append(f"Shared env group: {self.entry.shared_env_group}\n  - {resolve_app_path(self.app_root, self.entry.shared_env_path)}")
        if self.entry.shared_helper_note:
            blocks.append(f"Note: {self.entry.shared_helper_note}")

        self.paths_lbl.setText("\n\n".join([b for b in blocks if b.strip()]))

        self.refresh_visibility()

    def refresh_visibility(self) -> None:
        hidden = self.is_hidden()
        self.badge.setText(self._base_status + (" • Hidden" if hidden else ""))
        # Button states
        self.btn_remove.setVisible(bool(getattr(self.entry, "can_remove", True)))
        can_hide = bool(getattr(self.entry, "can_hide", True))
        if not can_hide:
            self.btn_hide.setVisible(False)
            self.btn_unhide.setVisible(False)
        else:
            self.btn_unhide.setVisible(hidden)
            self.btn_hide.setVisible(not hidden)


    def _request_refresh_all(self) -> None:
        """Refresh only the owning manager, not arbitrary ancestors."""
        w = self.parentWidget()
        while w is not None:
            if isinstance(w, RemoveHidePane):
                w.refresh_all()
                return
            w = w.parentWidget()

    def _request_visibility_refresh(self) -> None:
        w = self.parentWidget()
        while w is not None:
            if isinstance(w, RemoveHidePane):
                w.schedule_visibility_refresh(self.entry.id)
                return
            w = w.parentWidget()

    def on_hide(self) -> None:
        self.set_hidden(True)
        self._request_visibility_refresh()

    def on_unhide(self) -> None:
        self.set_hidden(False)
        self._request_visibility_refresh()

    def on_remove(self) -> None:
        if not getattr(self.entry, "can_remove", True):
            return
        # Confirmation
        msg = QtWidgets.QMessageBox(self)
        msg.setIcon(QtWidgets.QMessageBox.Warning)
        msg.setWindowTitle("Delete model/env")
        msg.setText(f"Delete files for: {self.entry.title}?")
        msg.setInformativeText("This will delete model folders and (if allowed) the environment folder(s).")
        msg.setStandardButtons(QtWidgets.QMessageBox.Cancel | QtWidgets.QMessageBox.Ok)
        msg.setDefaultButton(QtWidgets.QMessageBox.Cancel)
        ret = msg.exec()
        if ret != QtWidgets.QMessageBox.Ok:
            return

        _prepare_live_widgets_for_entry_removal(self.entry.id)
        results = remove_entry(self.app_root, self.registry, self.entry)
        # Refresh any open tool pane again after deletion so installation badges
        # and backend placeholders immediately reflect the files now on disk.
        _prepare_live_widgets_for_entry_removal(self.entry.id)

        # Show result dialog
        ok_all = all(ok for ok, _ in results)
        out = "\n".join([("✓ " if ok else "✗ ") + text for ok, text in results])

        res = QtWidgets.QMessageBox(self)
        res.setWindowTitle("Delete results")
        res.setIcon(QtWidgets.QMessageBox.Information if ok_all else QtWidgets.QMessageBox.Warning)
        res.setText("Done." if ok_all else "Completed with some errors.")
        res.setDetailedText(out)
        res.setStandardButtons(QtWidgets.QMessageBox.Ok)
        res.exec()

        self._request_refresh_all()


class RemoveHidePane(QtWidgets.QWidget):
    def __init__(self, app_root: str, state_path: str, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.app_root = app_root
        self.registry = build_registry()
        self.state_path = os.path.join(os.path.abspath(app_root), "presets", "setsave", "remove_hide_state.json")
        self.state = load_state(self.state_path)

        # Drop any hide flags for entries that can't be hidden (keeps UI sane if the state file is old).
        try:
            non_hideable = {e.id for e in self.registry if not getattr(e, "can_hide", True)}
            hidden_ids = set(self.state.get("hidden_ids", []))
            cleaned = sorted([x for x in hidden_ids if x not in non_hideable])
            if cleaned != self.state.get("hidden_ids", []):
                self.state["hidden_ids"] = cleaned
                save_state(self.state_path, self.state)
        except Exception:
            pass

        # Header info
        self.header_lbl = QtWidgets.QLabel(
            "<b>FrameVision Optional installs Remove &amp; Hide</b><br>"
            "_________________________________________________<br>"
            "Hide and /or delete what you don't need.<br>"
            "Click 'Restart App' after hiding/unhiding to apply changes."
        )
        self.header_lbl.setTextFormat(QtCore.Qt.RichText)
        self.header_lbl.setWordWrap(True)

        # Controls
        self.chk_show_hidden = QtWidgets.QCheckBox("Show hidden")
        self.chk_show_hidden.setChecked(bool(self.state.get("show_hidden_in_manager", False)))
        self.chk_show_hidden.stateChanged.connect(self.on_show_hidden_changed)

        self.btn_restart = QtWidgets.QPushButton("Restart App")
        self.btn_restart.clicked.connect(self.on_restart_app)

        self.btn_refresh = QtWidgets.QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.refresh_all)

        self.info_lbl = QtWidgets.QLabel("")
        self.info_lbl.setWordWrap(True)

        ctrl = QtWidgets.QHBoxLayout()
        ctrl.addWidget(self.chk_show_hidden)
        ctrl.addStretch(1)
        ctrl.addWidget(self.btn_restart)
        ctrl.addWidget(self.btn_refresh)

        # Scroll area with cards
        self.cards_container = QtWidgets.QWidget()
        self.cards_layout = QtWidgets.QVBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(0, 0, 0, 0)
        self.cards_layout.setSpacing(10)
        self.cards_layout.addStretch(1)
        self._cards: Dict[str, EntryCard] = {}
        self._dirty_cards = set()
        self._visibility_timer = QtCore.QTimer(self)
        self._visibility_timer.setSingleShot(True)
        self._visibility_timer.setInterval(0)
        self._visibility_timer.timeout.connect(self._apply_visibility_refresh)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.cards_container)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.header_lbl)
        lay.addLayout(ctrl)
        lay.addWidget(self.info_lbl)
        lay.addWidget(self.scroll)

        self.refresh_all()

    def on_show_hidden_changed(self) -> None:
        self.state["show_hidden_in_manager"] = bool(self.chk_show_hidden.isChecked())
        if not save_state(self.state_path, self.state):
            self.state["show_hidden_in_manager"] = not self.chk_show_hidden.isChecked()
            blocker = QtCore.QSignalBlocker(self.chk_show_hidden)
            self.chk_show_hidden.setChecked(self.state["show_hidden_in_manager"])
            del blocker
            QtWidgets.QMessageBox.warning(self, "Save failed", "Could not save manager preferences.")
            return
        self._dirty_cards.update(self._cards)
        self._visibility_timer.start()

    def on_restart_app(self) -> None:
        try:
            from helpers.app_lifecycle import request_restart
        except ImportError:
            from app_lifecycle import request_restart
        request_restart(self)

    def schedule_visibility_refresh(self, entry_id: str) -> None:
        self._dirty_cards.add(entry_id)
        self._visibility_timer.start()

    @QtCore.Slot()
    def _apply_visibility_refresh(self) -> None:
        dirty = self._dirty_cards.copy()
        self._dirty_cards.clear()
        show_hidden = self.chk_show_hidden.isChecked()
        hidden_ids = set(self.state.get("hidden_ids", []))
        for entry_id in dirty:
            card = self._cards.get(entry_id)
            if card is None:
                continue
            card.refresh_visibility()
            card.setVisible(show_hidden or entry_id not in hidden_ids or not card.entry.can_hide)
        self._update_counts()

    def _update_counts(self) -> None:
        hidden_ids = set(self.state.get("hidden_ids", []))
        show_hidden = self.chk_show_hidden.isChecked()
        hidden_count = sum(e.can_hide and e.id in hidden_ids for e in self.registry)
        installed_count = sum(card._installed for card in self._cards.values()
                              if show_hidden or not card.is_hidden())
        self.info_lbl.setText(
            f"App root: {self.app_root}\n"
            f"Installed entries detected: {installed_count} / {len(self.registry)}\n"
            f"Hidden entries: {hidden_count} (toggle 'Show hidden' to reveal)"
        )

    def refresh_all(self) -> None:
        # Build once. Only explicit Refresh or Delete rechecks disk status.
        self._visibility_timer.stop()
        self._dirty_cards.clear()
        show_hidden = self.chk_show_hidden.isChecked()
        for e in self.registry:
            card = self._cards.get(e.id)
            if card is None:
                card = EntryCard(self.cards_container, self.app_root, self.registry, e, self.state, self.state_path)
                self._cards[e.id] = card
                self.cards_layout.insertWidget(self.cards_layout.count() - 1, card)
            else:
                card.refresh()
            card.setVisible(show_hidden or not card.is_hidden())
        self._update_counts()


class StandaloneWindow(QtWidgets.QMainWindow):
    def __init__(self, app_root: str, state_path: str):
        super().__init__()
        self.setWindowTitle("Remove / Hide (Model Manager) — Standalone")
        self.resize(1000, 750)

        pane = RemoveHidePane(app_root=app_root, state_path=state_path)
        self.setCentralWidget(pane)


# -------------------------
# Entry points
# -------------------------


def guess_app_root() -> str:
    """Guess app root as parent of the folder that contains this script (helpers/...)."""
    here = os.path.abspath(os.path.dirname(__file__))
    return os.path.abspath(os.path.join(here, os.pardir))


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="FrameVision remove/hide manager")
    parser.add_argument("--root", default=os.environ.get("FRAMEVISION_ROOT", ""), help="FrameVision app root (defaults to parent of helpers)")
    args = parser.parse_args(argv)

    app_root = args.root.strip() or guess_app_root()
    app_root = os.path.abspath(app_root)

    # Set organization/application for QStandardPaths consistency
    QtCore.QCoreApplication.setOrganizationName("FrameVision")
    QtCore.QCoreApplication.setApplicationName("FrameVision")

    app = QtWidgets.QApplication(sys.argv)
    state_path = os.path.join(app_root, "presets", "setsave", "remove_hide_state.json")

    win = StandaloneWindow(app_root=app_root, state_path=state_path)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
