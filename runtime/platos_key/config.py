"""Opt-in H3 donor paths. Existing Ridge selection and native discovery are preserved."""
from pathlib import Path
import json
import math
import os
import tempfile
from runtime.paths import MODELS, ROOT

BASE = MODELS / 'platos_key'
TOKENIZER_DIR = BASE / 'qwen35_tokenizer'
TOKENIZER_FILES = ('vocab.json', 'merges.txt', 'tokenizer_config.json')
DONORS = {'2b': 2048, '4b': 2560, '9b': 4096}
LAYERS = {'2b': 24, '4b': 32, '9b': 32}
SELECTION = ROOT / 'presets' / 'setsave' / 'minimax_h3_platos_key.json'
SINK_NAME = 'h3_qwen32b_token0_sink.safetensors'
SINK_URL = 'https://raw.githubusercontent.com/alisson-anjos/ComfyUI-H3-Text-Encoders/main/keys/' + SINK_NAME
VARIANT_LABELS = {'ridge': 'Ridge (original)', 'lora': 'LoRA (recommended; text-only)', 'lora_vision': 'LoRA + Vision (experimental)'}


def variants(size):
    if size not in DONORS:
        raise ValueError(f'Unknown Plato donor size: {size}')
    return ('ridge', 'lora', 'lora_vision') if size in ('2b', '9b') else ('ridge', 'lora')


def _read_selection():
    if not SELECTION.is_file():
        return {}
    data = json.loads(SELECTION.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Invalid Plato adapter selection JSON')
    return data


def selected_variant(size):
    variant = _read_selection().get(size, 'ridge')
    if variant not in variants(size):
        raise ValueError(f'Unsupported Plato adapter {variant!r} for {size}')
    return variant


def save_variant(size, variant):
    if variant not in variants(size):
        raise ValueError(f'Unsupported Plato adapter {variant!r} for {size}')
    data = _read_selection()
    data[size] = variant
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.plato-', suffix='.tmp', dir=SELECTION.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        os.replace(name, SELECTION)
    finally:
        Path(name).unlink(missing_ok=True)


def donor_path(size):
    return BASE / f'qwen3.5_{size}_bf16.safetensors'


def adapter_path(size, variant=None):
    variant = selected_variant(size) if variant is None else variant
    if variant not in variants(size):
        raise ValueError(f'Unsupported Plato adapter {variant!r} for {size}')
    return BASE / f'minimax_h3_32b_pk_{variant}_qwen3.5_{size}.safetensors'


def sink_path():
    return BASE / SINK_NAME


def missing_dependencies(size, variant=None):
    variant = selected_variant(size) if variant is None else variant
    required = [adapter_path(size, variant), *(TOKENIZER_DIR / n for n in TOKENIZER_FILES)]
    if variant != 'ridge':
        required.append(sink_path())
    return [p for p in required if not p.is_file()]


def donor_size(path):
    name = Path(path).name.lower() if path else ''
    return next((size for size in DONORS if name == donor_path(size).name), None)


def layer_spec(metadata, size):
    """HF hidden-state indices: 0 is embeddings, N is final normalized state."""
    n = LAYERS[size]
    raw = metadata.get('donor_layers')
    if raw:
        values = json.loads(raw)
        if not isinstance(values, list) or not values or any(type(v) is not int for v in values):
            raise ValueError('Invalid donor_layers metadata')
        indices = [v if v >= 0 else n + 1 + v for v in values]
        if any(not 0 <= v <= n for v in indices):
            raise ValueError(f'Plato donor layer outside Qwen {size} range')
        return tuple(indices)
    tap = int(metadata.get('donor_layer') or metadata.get('tap_layer') or '-1')
    if tap == -1:
        return None
    index = tap if tap >= 0 else n + 1 + tap
    if not 0 <= index <= n:
        raise ValueError('Invalid Plato tap layer')
    return (index,)


def validate_sink(path=None):
    from safetensors import safe_open
    import torch
    with safe_open(str(path or sink_path()), framework='pt', device='cpu') as f:
        t = f.get_tensor('token0_sink').float().reshape(-1)
    if t.numel() != 5120 or not bool(torch.isfinite(t).all()) or not 50 < float(t.square().mean().sqrt()) < 1000:
        raise ValueError('Invalid H3 token-0 attention sink vector')
    return t


def validate_donor(path, variant=None):
    from safetensors import safe_open
    size = donor_size(path)
    if not size:
        raise ValueError('Unknown Plato donor filename')
    variant = selected_variant(size) if variant is None else variant
    dim = DONORS[size]
    with safe_open(str(path), framework='pt', device='cpu') as f:
        keys = set(f.keys())
        prefix = 'model.language_model.'
        if prefix + 'layers.0.linear_attn.A_log' not in keys:
            raise ValueError('Missing Qwen3.5 checkpoint signature')
        if tuple(f.get_slice(prefix + 'layers.0.input_layernorm.weight').get_shape()) != (dim,):
            raise ValueError('Qwen3.5 donor dimension mismatch')
        if not any(k.startswith('model.visual.') for k in keys):
            raise ValueError('Donor lacks vision weights; existing Qwen3.5 BF16 checkpoint required')
    key = adapter_path(size, variant)
    with safe_open(str(key), framework='pt', device='cpu') as f:
        keys = set(f.keys())
        md = f.metadata() or {}
        layers = layer_spec(md, size)
        if variant == 'ridge' and layers is not None:
            raise ValueError('Original Ridge mode supports only the calibrated final-layer key')
        width = dim * (len(layers) if layers is not None else 1)
        shapes = {'R': (width, 5120), 'donor_mean': (width,), 'target_mean': (5120,)}
        if variant == 'lora_vision':
            shapes.update({'vision_R': (width, 5120), 'vision_donor_mean': (width,), 'vision_target_mean': (5120,)})
        for name, shape in shapes.items():
            if name not in keys or tuple(f.get_slice(name).get_shape()) != shape:
                raise ValueError(f'Adapter {name} dimension mismatch; expected {shape}')
        if 'scale' not in keys or math.prod(f.get_slice('scale').get_shape()) != 1:
            raise ValueError('Adapter scale missing or malformed')
        a = {k[:-7] for k in keys if k.startswith('te_lora.') and k.endswith('.lora_A')}
        b = {k[:-7] for k in keys if k.startswith('te_lora.') and k.endswith('.lora_B')}
        if variant != 'ridge':
            if md.get('has_te_lora', '').lower() != 'true' or not a or a != b:
                raise ValueError('Unified adapter is missing complete bundled TE LoRA pairs')
            rank = float(md.get('lora_rank', '32'))
            alpha = float(md.get('lora_alpha', str(rank)))
            if not math.isfinite(rank) or not math.isfinite(alpha) or rank <= 0 or alpha <= 0:
                raise ValueError('Invalid bundled TE LoRA rank/alpha')
            for name in a:
                ash = f.get_slice(name + '.lora_A').get_shape()
                bsh = f.get_slice(name + '.lora_B').get_shape()
                if len(ash) != 2 or len(bsh) != 2 or ash[0] != bsh[1] or ash[0] != rank:
                    raise ValueError(f'Malformed bundled TE LoRA pair {name}')
        elif a or b or md.get('has_te_lora', '').lower() == 'true':
            raise ValueError('A trained LoRA adapter cannot be loaded as Ridge')
        if variant == 'lora' and any(k.startswith('vision_') for k in keys):
            raise ValueError('Use LoRA + Vision mode for a vision adapter')
    if variant != 'ridge':
        validate_sink()
    for name in TOKENIZER_FILES:
        if not (TOKENIZER_DIR / name).is_file():
            raise FileNotFoundError(f'Missing Qwen3.5 tokenizer asset: {name}')
    return size
