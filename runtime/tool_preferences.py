"""Portable tool preferences with a one-time, read-only Registry migration.

Global FrameVision settings are deliberately not redirected by this module.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
_STORES = {}
_LOCK = threading.RLock()

# Only these tool-owned keys may be read from the old Registry namespaces.
_RULES = {
    'meme': [('FrameVision', ('meme/',), ())],
    'rife': [('FrameVision', ('rife/', 'check/interp_', 'combo/interp_'), ())],
    'frames': [('FrameVision', ('frames/',), ())],
    'txt2img': [('FrameVision', (), (
        'backend_text', 'a1111_url', 'qwen_cli_template', 'sd_cli_path',
        'zimage_gguf_model_path', 'zimage_gguf_instruct_path', 'zimage_gguf_vae_path',
        'qwen2512_model_path', 'qwen2512_offload_cpu', 'qwen2512_flow_shift',
        'txt2img_lora_root', 'txt2img_prompt_preset'))],
    'tools': [('FrameVision', ('ToolsPane/',), ())],
    'upscaler': [('Upscaler', (), ('dml_model', 'ModelsRoot'))],
    'describer': [
        ('Describe', (), ('models_root', 'advanced_open', 'detail_level', 'decode_style',
                         'engine_key', 'warm_on_load', 'keep_in_memory', 'max_new_tokens',
                         'min_length', 'no_repeat_ngram_size', 'temperature', 'top_p',
                         'top_k', 'repetition_penalty')),
        ('FrameVision', (), ('describe_cpu_threads', 'describe_preset',
                            'describe_detail_level', 'describe_decode_style',
                            'describe_promptify', 'describe_negative')),
    ],
}


def _encode(value):
    if isinstance(value, bytes) or type(value).__name__ == 'QByteArray':
        return {'__qt_bytearray__': base64.b64encode(bytes(value)).decode('ascii')}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


def _decode(value):
    if isinstance(value, dict) and set(value) == {'__qt_bytearray__'}:
        from PySide6.QtCore import QByteArray
        return QByteArray(base64.b64decode(value['__qt_bytearray__']))
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict):
        return {k: _decode(v) for k, v in value.items()}
    return value


def _legacy_values(name):
    from PySide6.QtCore import QSettings
    result = {}
    for application, prefixes, keys in _RULES[name]:
        old = QSettings('FrameVision', application)
        selected = set(keys)
        if prefixes:
            selected.update(k for k in old.allKeys() if k.startswith(prefixes))
        for key in selected:
            if old.contains(key):
                result[key] = _encode(old.value(key))
    return result


class ToolPreferences:
    """The small value/setValue/sync interface used by FrameVision's tool GUIs."""

    def __init__(self, path, *, migrate=None):
        self.path = Path(path).resolve()
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            document = self._read()
            if not document.get('registry_migration_complete', False):
                # Existing JSON always wins. Never delete or change Registry values.
                migrated = migrate() if migrate is not None else {}
                migrated.update(document['values'])
                document['values'] = migrated
                document['registry_migration_complete'] = True
                self._write(document)

    @contextmanager
    def _locked(self):
        with self._lock:
            with open(str(self.path) + '.lock', 'a+b') as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b'0')
                    handle.flush()
                deadline = time.monotonic() + 2.0
                while True:
                    try:
                        handle.seek(0)
                        if os.name == 'nt':
                            import msvcrt
                            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        else:
                            import fcntl
                            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f'Tool preferences are busy: {self.path}')
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    handle.seek(0)
                    if os.name == 'nt':
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle, fcntl.LOCK_UN)

    def _read(self):
        if not self.path.exists():
            return {'schema_version': 1, 'values': {}}
        with self.path.open('r', encoding='utf-8-sig') as handle:
            document = json.load(handle)
        if not isinstance(document, dict) or not isinstance(document.get('values'), dict):
            raise ValueError(f'Invalid tool preferences; original preserved: {self.path}')
        return document

    def _write(self, document):
        # Validate before touching the destination, then replace atomically.
        text = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        temporary = None
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=self.path.parent,
                                             prefix=self.path.name + '.', suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(text)
            os.replace(temporary, self.path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def value(self, key, defaultValue=None, type=None):
        with self._lock:
            value = _decode(self._read()['values'].get(str(key), defaultValue))
        if type is None or value is None:
            return value
        try:
            if type is bool and isinstance(value, str):
                return value.strip().lower() not in ('', '0', 'false', 'no', 'off')
            return type(value)
        except (ValueError, TypeError):
            return defaultValue

    def setValue(self, key, value):
        with self._locked():
            document = self._read()
            encoded = _encode(value)
            if str(key) in document['values'] and document['values'][str(key)] == encoded:
                return
            document['values'][str(key)] = encoded
            self._write(document)

    def contains(self, key):
        return str(key) in self._read()['values']

    def allKeys(self):
        return list(self._read()['values'])

    def sync(self):
        # setValue writes through; readers always see the current JSON.
        pass

    def fileName(self):
        return str(self.path)


def tool_preferences(name):
    if name not in _RULES:
        raise KeyError(name)
    with _LOCK:
        if name not in _STORES:
            _STORES[name] = ToolPreferences(
                ROOT / 'presets' / 'setsave' / f'{name}_preferences.json',
                migrate=lambda: _legacy_values(name))
        return _STORES[name]
