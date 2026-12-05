"""Trained adapter helpers for the embedded Qwen3.5 encoder.

Based on the upstream Plato's Key v0.4.1 adapter format and temporary
activation hooks (alisson-anjos/ComfyUI-H3-Text-Encoders, GPL-3.0).
No weights are merged into the checkpoint or permanently placed on CUDA.
"""
from contextlib import contextmanager
import re


def read_extensions(path, variant):
    from safetensors import safe_open
    pairs, vision = {}, None
    scale = 1.0
    with safe_open(str(path), framework='pt', device='cpu') as f:
        meta = f.metadata() or {}
        if variant != 'ridge':
            rank = float(meta.get('lora_rank', '32'))
            scale = float(meta.get('lora_alpha', str(rank))) / rank
            for key in f.keys():
                if key.startswith('te_lora.') and key.endswith('.lora_A'):
                    base = key[:-7]
                    pairs[base[len('te_lora.'):]] = (f.get_tensor(key), f.get_tensor(base + '.lora_B'))
        if variant == 'lora_vision':
            vision = tuple(f.get_tensor(k) for k in ('vision_R', 'vision_donor_mean', 'vision_target_mean'))
    return pairs, scale, vision


def _layer_name(name):
    # HF PEFT and Comfy put the same language layers under different roots.
    match = re.search(r'(?:^|\.)layers\.(\d+)\.(.+)$', name)
    return f'layers.{match.group(1)}.{match.group(2)}' if match else None


def match_lora_modules(language_model, pairs):
    if not pairs:
        return []
    by_name = {}
    for name, module in language_model.named_modules():
        canonical = _layer_name(name)
        if canonical:
            if canonical in by_name:
                raise RuntimeError(f'Ambiguous Qwen language module {canonical}')
            by_name[canonical] = module
    matches = []
    seen = set()
    for name, (a, b) in pairs.items():
        module = by_name.get(_layer_name(name))
        if module is None or id(module) in seen:
            raise RuntimeError(f'Unmatched or duplicate Plato TE LoRA module: {name}')
        if (getattr(module, 'in_features', None) != a.shape[1] or
                getattr(module, 'out_features', None) != b.shape[0]):
            raise RuntimeError(f'Plato TE LoRA dimensions do not match Qwen module: {name}')
        seen.add(id(module))
        matches.append((module, a, b))
    return matches


@contextmanager
def temporary_lora(matches, scale):
    import torch
    from torch.nn import functional as F
    handles = []
    called = set()
    def hook_for(index, a, b):
        def hook(module, args, output):
            if not args or not torch.is_tensor(args[0]) or not torch.is_tensor(output):
                raise RuntimeError('Unexpected bundled Plato LoRA linear activation')
            x = args[0]
            # Match the execution device, not the storage device of offloaded weights.
            delta = F.linear(F.linear(x, a.to(device=x.device, dtype=x.dtype)),
                             b.to(device=x.device, dtype=x.dtype)) * scale
            called.add(index)
            return output + delta.to(device=output.device, dtype=output.dtype)
        return hook
    try:
        for index, (module, a, b) in enumerate(matches):
            handles.append(module.register_forward_hook(hook_for(index, a, b)))
        yield called
        if len(called) != len(matches):
            raise RuntimeError(f'Only {len(called)}/{len(matches)} bundled TE LoRA hooks executed')
    finally:
        for handle in handles:
            handle.remove()


def pack_layers(hidden, indices):
    import torch
    if indices is None:
        if hidden.ndim != 3:
            raise RuntimeError('Expected final-layer Qwen conditioning')
        return hidden
    capture = sorted(set(indices))
    if hidden.ndim != 4 or hidden.shape[1] != len(capture):
        raise RuntimeError(f'Expected {len(capture)} selected Qwen hidden states; got {tuple(hidden.shape)}')
    return torch.cat([hidden[:, capture.index(i)] for i in indices], dim=-1)


def forced_text_tokens(text, target_tokenizer, donor_tokenizer):
    """Upstream forced segmentation; retain last donor subtoken per Qwen piece."""
    qids = target_tokenizer(text, add_special_tokens=False)['input_ids']
    if not qids:
        return [], []
    ids, last = [], []
    fallback = donor_tokenizer(' ', add_special_tokens=False)['input_ids'] or [0]
    for token in qids:
        piece = target_tokenizer.decode([token])
        ids.extend(donor_tokenizer(piece, add_special_tokens=False)['input_ids'] or fallback)
        last.append(len(ids) - 1)
    return ids, last


def project_vision(mapped, hidden, tags, vision):
    if vision is None or not bool((tags == 0).any()):
        return mapped
    import torch
    r, dm, tm = vision
    mask = (tags == 0).to(hidden.device)
    h = hidden[:, mask].float()
    out = (h - dm.to(device=h.device, dtype=torch.float32)) @ r.to(device=h.device, dtype=torch.float32)
    out += tm.to(device=h.device, dtype=torch.float32)
    mapped[:, mask.to(mapped.device)] = out.to(mapped)
    return mapped


def inject_sink(mapped, sink):
    # Same conditional replacement as upstream; no token insertion/shift.
    if sink is None or mapped.ndim != 3 or mapped.shape[1] < 2 or mapped.shape[2] != 5120:
        return False
    if float(mapped[:, 0].float().square().mean().sqrt()) >= 50:
        return False
    mapped[:, 0] = sink.to(mapped)
    return True
