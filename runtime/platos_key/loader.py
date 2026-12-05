"""Embedded Comfy donor loader with experimental H3 multimodal conditioning."""
from time import perf_counter
from runtime.platos_key.config import donor_size, validate_donor, adapter_path, selected_variant, layer_spec, validate_sink


def make_tokens(text, tokenize_ids, vision_ids, pad_id, name, images=(), minimax_ref_items=None, return_word_ids=False):
    """Preserve native H3 order, labels, timestamps and donor-specific vision IDs."""
    import torch
    entries = []
    def add_text(value):
        entries.extend((tid, 1.0) for tid in tokenize_ids(value))
    def add_vision(data, video=False):
        entries.extend([(vision_ids[0], 1.0), ({'type':'image', 'original_type':'image', 'data':data, 'minimax_video_block':video}, 1.0), (vision_ids[1], 1.0)])
    if minimax_ref_items:
        counters = {'image':0, 'audio':0, 'video':0}
        for item in minimax_ref_items:
            kind = item['type']; counters[kind] += 1
            label = {'image':'Picture','audio':'Audio','video':'Video'}[kind]
            add_text(f'<{label} {counters[kind]}>: ')
            if kind == 'image':
                add_vision(item['data'])
            elif kind == 'video':
                frames = item['data']
                times = item.get('timestamps')
                times = list(times) if times is not None else [i/2 for i in range(len(frames))]
                if not len(frames) or len(times) != len(frames):
                    raise ValueError('Invalid H3 reference video timestamps')
                if len(frames) % 2:
                    frames = torch.cat([frames, frames[-1:]], dim=0); times.append(times[-1])
                for i in range(0, len(frames), 2):
                    add_text(f'<{(times[i]+times[i+1])/2:.1f} seconds>')
                    add_vision(frames[i:i+2], True)
    else:
        for i, img in enumerate(images or (), 1):
            add_text(f'<Picture {i}>: '); add_vision(img)
    add_text(text)
    if not entries: entries.append((pad_id, 1.0))
    if return_word_ids: entries = [e + (0,) for e in entries]
    return {name:[entries]}


def load_h3_clip(path):
    import comfy.sd
    if not donor_size(path):
        return comfy.sd.load_clip([str(path)], clip_type=comfy.sd.CLIPType.MINIMAX)
    import torch
    from comfy.text_encoders.minimax import process_video_block, token_tags_from_embeds_info
    from runtime.platos_key.core import load_platos_key, apply_platos_key
    from runtime.platos_key.trained import (read_extensions, match_lora_modules, temporary_lora,
        pack_layers, project_vision, inject_sink, forced_text_tokens)
    size = donor_size(path)
    variant = selected_variant(size)
    validate_donor(path, variant)
    start = perf_counter()
    key_path = adapter_path(size, variant)
    key = load_platos_key(key_path)
    layers = layer_spec(key.metadata, size)
    pairs, scale, vision = read_extensions(key_path, variant)
    sink = validate_sink() if variant != 'ridge' else None
    clip = comfy.sd.load_clip([str(path)], clip_type=comfy.sd.CLIPType.MINIMAX)
    name = f'qwen35_{size}'
    inner = getattr(clip.cond_stage_model, name)
    transformer = inner.transformer
    tokenizer = getattr(clip.tokenizer, name).tokenizer
    vision_ids = tuple(tokenizer.convert_tokens_to_ids(t) for t in ('<|vision_start|>','<|vision_end|>'))
    if any(i is None or tokenizer.convert_ids_to_tokens(i) != t for i,t in zip(vision_ids, ('<|vision_start|>','<|vision_end|>'))):
        raise RuntimeError('Qwen3.5 vision token IDs not found')
    clip.clip_layer(None)
    layer = 'last' if layers is None else sorted(set(layers))
    inner.layer = layer; inner.layer_idx = None
    inner.options_default = (layer, None, inner.options_default[2])
    inner.layer_norm_hidden_state = layers is None
    matches = match_lora_modules(transformer.model, pairs)
    # Same tokenizer family; obey forced-seg metadata when present for text-only encoding.
    target_tokenizer = None
    if variant != 'ridge' and key.metadata.get('alignment') == 'forced_qwen_seg':
        from pathlib import Path
        import comfy.text_encoders.qwen3vl as native_qwen
        from transformers import Qwen2Tokenizer
        target_tokenizer = Qwen2Tokenizer.from_pretrained(str(Path(native_qwen.__file__).parent / 'qwen25_tokenizer'), local_files_only=True)
    elif variant != 'ridge' and key.metadata.get('alignment') == 'char_overlap_qwen':
        raise RuntimeError('Cross-family char-overlap adapters are not supported by this Qwen-only loader')
    forced_maps = {}
    # No chat wrapper, synthetic thinking tokens or silent dropping of references.
    def tokenize(text, return_word_ids=False, images=(), minimax_ref_items=None, **kwargs):
        # Standard trained keys deliberately omit donor vision tokens (H3 VAE
        # latents/keyframes are independent and remain in the worker payload).
        use_visual = variant != 'lora'
        has_visual = (any(i.get('type') in ('image', 'video') for i in minimax_ref_items)
                      if minimax_ref_items else bool(images))
        if variant == 'lora' and has_visual:
            print('[PLATO] Text-only LoRA: reference VAE conditioning retained; donor vision tokens omitted', flush=True)
        if target_tokenizer is not None and not (use_visual and has_visual) and text:
            ids, last = forced_text_tokens(text, target_tokenizer, tokenizer)
            if ids:
                items = [(i, 1.0, 0) if return_word_ids else (i, 1.0) for i in ids]
                result = {name: [items]}
                forced_maps.clear()
                forced_maps[id(result)] = (result, last)
                return result
        forced_maps.clear()
        return make_tokens(text, lambda s: tokenizer(s, add_special_tokens=False)['input_ids'], vision_ids,
            inner.special_tokens['pad'], name, images if use_visual else (),
            minimax_ref_items if use_visual else None, return_word_ids)
    clip.tokenize = tokenize
    original_preprocess = transformer.preprocess_embed
    def preprocess(embed, device):
        if embed.get('minimax_video_block'):
            patches, grid = process_video_block(embed['data'])
            return transformer.visual(patches.to(device, dtype=torch.float32), grid), grid
        return original_preprocess(embed, device)
    transformer.preprocess_embed = preprocess
    original_forward = transformer.forward
    state = {'tags': None, 'vision_count': 0}
    def forward(*args, **kwargs):
        # Comfy passes embeds_info by keyword; spans include expanded vision tokens.
        embeds = kwargs['embeds']; info = kwargs.get('embeds_info', [])
        state['tags'] = token_tags_from_embeds_info(embeds.shape[1], info)
        state['vision_count'] = sum(e.get('type') == 'image' for e in info)
        return original_forward(*args, **kwargs)
    transformer.forward = forward
    original_encode = clip.encode_from_tokens_scheduled
    def encode(tokens, *args, **kwargs):
        state['tags'] = None; state['vision_count'] = 0
        t = perf_counter()
        with temporary_lora(matches, scale):
            result = original_encode(tokens, *args, **kwargs)
        encoded = perf_counter()
        forced = forced_maps.pop(id(tokens), None)
        indices = forced[1] if forced is not None and forced[0] is tokens else None
        sink_applied = False
        expected_vision = sum(isinstance(pair[0], dict) and pair[0].get('type') == 'image' for batch in tokens[name] for pair in batch)
        for entry in result:
            hidden, meta = entry
            tags = state['tags']
            if hidden.ndim not in (3, 4) or tags is None or len(tags) != hidden.shape[-2]:
                raise RuntimeError('Plato H3 token/tag shape mismatch')
            if state['vision_count'] != expected_vision or (expected_vision and not bool((tags == 0).any())):
                raise RuntimeError('Plato H3 visual conditioning was lost')
            # Projection uses the upstream calibrated affine transform.
            device = torch.device(clip.patcher.load_device)
            if device.type != 'cuda':
                raise RuntimeError('Plato H3 requires a CUDA text encoder device')
            if indices is not None:
                idx = torch.tensor(indices, device=hidden.device, dtype=torch.long)
                hidden = hidden.index_select(-2, idx)
                tags = tags.index_select(0, idx.to(tags.device))
                if isinstance(meta.get('attention_mask'), torch.Tensor):
                    am = meta['attention_mask']
                    meta['attention_mask'] = am.index_select(-1, idx.to(am.device))
            packed = pack_layers(hidden.to(device), layers)
            projected = apply_platos_key(packed, key, strength=1.0)
            projected = project_vision(projected, packed, tags, vision)
            sink_applied = inject_sink(projected, sink) or sink_applied
            entry[0] = projected.to(hidden.device)
            meta['minimax_token_tags'] = tags
            meta['pooled_output'] = torch.zeros((hidden.shape[0], 5120), dtype=hidden.dtype, device=hidden.device)
        sink_status = 'applied' if sink_applied else ('unchanged' if sink is not None else 'off')
        print(f'[PLATO] encode={encoded-t:.2f}s projection={perf_counter()-encoded:.2f}s vision_blocks={expected_vision} lora_hooks={len(matches)} token0_sink={sink_status}', flush=True)
        return result
    clip.encode_from_tokens_scheduled = encode
    print(f'[PLATO] Qwen3.5 {size} BF16 + {variant} ready in {perf_counter()-start:.2f}s | layers={layers or "last"} | TE LoRA modules={len(matches)}', flush=True)
    return clip
