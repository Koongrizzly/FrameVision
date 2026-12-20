"""Read GrizzlyMax RefPack pixels and validate visual H3 RefMods without Torch.

RefPack assets remain unchanged. Extracted PNGs live in a persistent cache
because queued external commands must still find them after an app restart.
"""
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import uuid
import zlib

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "runtime" / "fv_tela" / "taomate_refpack_cache"
PACK_LIBRARY = ROOT / "assets" / "refpacks"
MOD_LIBRARY = ROOT / "models" / "minimax_h3" / "refmods"
PACK_FORMAT = "grizzlymax-h3-refpack-v1"
BUNDLE_FORMAT = "grizzlymax-h3-bundle-v1"
MAX_REFS = 4


def read_header(path):
    path = Path(path).resolve()
    if not path.is_file() or path.suffix.lower() != ".safetensors":
        raise ValueError(f"Expected a saved safetensors reference: {path}")
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= 16 * 1024 * 1024 or n > path.stat().st_size - 8:
            raise ValueError(f"Invalid safetensors header: {path.name}")
        info = json.loads(f.read(n))
    if not isinstance(info, dict):
        raise ValueError(f"Invalid reference header: {path.name}")
    return info, n + 8


def pack_entries(paths):
    """Expand native bundle JSONs and return selectable visual entries in order."""
    packs = []
    for path in paths:
        path = Path(path).resolve()
        if path.suffix.lower() == ".json":
            info = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(info, dict) or info.get("format") != BUNDLE_FORMAT:
                raise ValueError(f"Not a GrizzlyMax RefPack bundle: {path.name}")
            children = info.get("packs")
            if not isinstance(children, list) or not children:
                raise ValueError(f"Empty or invalid RefPack bundle: {path.name}")
            for child in children:
                p = (path.parent / child).resolve()
                if p.suffix.lower() != ".safetensors":
                    raise ValueError("Nested RefPack bundles are not supported.")
                packs.append(p)
        else:
            packs.append(path)
    packs = list(dict.fromkeys(packs))
    if len(packs) > 25:
        raise ValueError("Select no more than 25 RefPacks (including bundle members).")
    result, skipped = [], []
    for pack in packs:
        header, start = read_header(pack)
        meta = header.get("__metadata__", {})
        if meta.get("format") != PACK_FORMAT:
            raise ValueError(f"Not a GrizzlyMax native RefPack: {pack.name}")
        entries = json.loads(meta["entries"])
        role = meta.get("role")
        if not isinstance(entries, list) or not 1 <= len(entries) <= 9:
            raise ValueError(f"Invalid RefPack entries: {pack.name}")
        for i, entry in enumerate(entries):
            if entry.get("kind") != "image":
                skipped.append(f"{pack.name} — {role or entry.get('kind', 'non-image')}")
                continue
            tensor = header.get(f"{i}.pixels", {})
            shape = tensor.get("shape")
            w, h = int(entry["width"]), int(entry["height"])
            if not (1 <= w <= 4096 and 1 <= h <= 4096):
                raise ValueError(f"Invalid image dimensions in {pack.name}")
            if tensor.get("dtype") != "F32" or shape not in ([1, h, w, 3], [h, w, 3]):
                raise ValueError(f"Unsupported packed RGB pixel tensor: {pack.name}, image {i+1}")
            offsets = tensor.get("data_offsets")
            if (not isinstance(offsets, list) or len(offsets) != 2 or
                not all(isinstance(v, int) for v in offsets) or offsets[0] < 0 or
                offsets[1] - offsets[0] != w*h*3*4 or
                start + offsets[1] > pack.stat().st_size):
                raise ValueError(f"Invalid packed image data: {pack.name}, image {i+1}")
            result.append(dict(pack=str(pack), index=i, width=w, height=h,
                               label=f"{pack.stem} — {role or 'Image'} {i+1} ({w} × {h})",
                               offset=start+offsets[0], size=offsets[1]-offsets[0]))
    return result, list(dict.fromkeys(skipped))


def _chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def extract_image(entry):
    """Export the cached RGB float pixels to a lossless PNG (8-bit RGB)."""
    pack = Path(entry["pack"])
    with pack.open("rb") as f:
        f.seek(entry["offset"])
        raw = f.read(entry["size"])
    if len(raw) != entry["size"]:
        raise ValueError(f"RefPack changed or is incomplete: {pack.name}")
    w, h = entry["width"], entry["height"]
    digest = hashlib.sha256(raw + struct.pack("<II", w, h)).hexdigest()[:16]
    CACHE.mkdir(parents=True, exist_ok=True)
    # Limit the filename length for Windows portable installations.
    out = CACHE / f"{pack.stem[:48]}_{entry['index']+1:02d}_{digest}.png"
    if out.is_file() and out.stat().st_size > 32:
        return out
    # NumPy is already present in many FrameVision installations; use it
    # when available to keep large pack extraction quick. No install needed.
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        values = np.frombuffer(raw, dtype="<f4")
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        rgb = (np.clip(values, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).tobytes()
    else:
        values = array("f")
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
        rgb = bytes(int(min(1.0, max(0.0, v))*255 + 0.5) if math.isfinite(v) else 0 for v in values)
    stride = w*3
    scanlines = b"".join(b"\0" + rgb[i:i+stride] for i in range(0, len(rgb), stride))
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(scanlines, 3)) + _chunk(b"IEND", b"")
    temp = out.with_name(out.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_bytes(png)
        os.replace(temp, out)
    finally:
        temp.unlink(missing_ok=True)
    return out


def visual_refmod(path):
    """Accept the visual v1-v4 standalone formats used by FrameVision/Tela."""
    path = Path(path).resolve()
    header, _ = read_header(path)
    meta = header.get("__metadata__", {})
    if meta.get("format") == PACK_FORMAT:
        raise ValueError(f"{path.name} is a RefPack. Use Add RefPacks instead.")
    raw = meta.get("refmod_meta") or meta.get("audio_refmod_meta")
    info = json.loads(raw) if raw else {}
    if not info and path.with_suffix(".json").is_file():
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    kind = info.get("kind") if isinstance(info, dict) else None
    if kind == "audio":
        raise ValueError("Voice RefMods are not supported by this test; TaoMate preserves the source audio.")
    latent = header.get("latent", {})
    if kind not in ("image", "video") or not latent.get("shape"):
        raise ValueError(f"{path.name}: select a standalone visual H3 RefMod (image or multi-view video).")
    return path
