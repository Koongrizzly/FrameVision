"""Inspect the portable installation without loading models or changing settings."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def local_path(path):
    """Serialize installation paths relative to the portable root."""
    value = Path(path).resolve()
    try:
        return value.relative_to(ROOT).as_posix()
    except ValueError:
        return str(value)


def probe(executable, *args):
    try:
        result = subprocess.run([str(executable), *args], cwd=ROOT,
                                capture_output=True, text=True, timeout=15,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return {'ok': result.returncode == 0,
                'message': (result.stdout or result.stderr).strip()[:1000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'ok': False, 'message': str(exc)}


def discover():
    """Read native schema and installed image catalog each time this is called."""
    from runtime.minimax_batch_import import _SUPPORTED, _ALIASES
    from runtime.h3_image.engine import installed_models

    settings_file = ROOT / 'presets/setsave/h3_image_settings.json'
    settings = json.loads(settings_file.read_text(encoding='utf-8-sig')) if settings_file.exists() else {}
    selections = {}
    for key in ('diffusion', 'encoder', 'vae', 'backend_python', 'backend_main'):
        saved = settings.get(key, '')
        candidate = Path(saved) if saved else None
        if candidate is not None and not candidate.is_absolute():
            candidate = ROOT / candidate
        selections[key] = {'configured': local_path(candidate) if candidate else None,
                           'exists': candidate.is_file() if candidate else False,
                           'inside_installation': candidate.is_relative_to(ROOT) if candidate else False}
    tools = {}
    for name, args in (('ffmpeg', ('-version',)), ('ffprobe', ('-version',)),
                       ('node', ('--version',)), ('git', ('--version',)),
                       ('nvidia-smi', ('--query-gpu=name,memory.total', '--format=csv,noheader'))):
        bundled = ROOT / 'presets/bin' / (name + '.exe')
        executable = str(bundled) if bundled.is_file() else shutil.which(name)
        tools[name] = {'path': local_path(executable) if executable else None,
                       **(probe(executable, *args) if executable else {'ok': False, 'message': 'Missing executable'})}
    return {
        'python': {'path': local_path(sys.executable), 'version': sys.version.split()[0]},
        'tools': tools,
        'dreamverse_checkout': (ROOT / 'models/dreamverse/harness/package.json').is_file(),
        'video': {'supported_fields': sorted(_SUPPORTED), 'aliases': _ALIASES,
                  'live_bridge': probe(sys.executable, '-m', 'runtime.codex_bridge', '--timeout', '5', 'status')},
        'image': {'installed_models': {key: [local_path(p) for p in paths]
                                     for key, paths in installed_models().items()},
                  'selections': selections},
        'agent_guides': [local_path(p) for p in (ROOT / 'AGENTS.md', ROOT / 'assets/H3_image_agent.md') if p.is_file()],
    }


if __name__ == '__main__':
    print(json.dumps(discover(), indent=2))
