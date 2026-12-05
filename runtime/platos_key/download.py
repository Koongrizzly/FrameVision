"""Optional donor and adapter preparation; reuse checkpoints in place."""
import argparse
from pathlib import Path
import os
from urllib.request import urlopen, Request
from runtime.platos_key.config import (DONORS, BASE, TOKENIZER_DIR, TOKENIZER_FILES,
    donor_path, adapter_path, donor_size, validate_donor, selected_variant, variants,
    save_variant, sink_path, SINK_URL, validate_sink)


def prepare_sink():
    target = sink_path()
    if target.is_file():
        validate_sink(target)
        return
    part = target.with_suffix('.safetensors.part')
    try:
        with urlopen(Request(SINK_URL, headers={'User-Agent': 'GrizzlyMax Plato adapter updater'}), timeout=45) as response:
            data = response.read(128 * 1024 + 1)
        if not data or len(data) > 128 * 1024:
            raise ValueError('Unexpected token-0 sink download size')
        part.write_bytes(data)
        validate_sink(part)
        os.replace(part, target)
        print('[PLATO] Downloaded and validated H3 token-0 sink', flush=True)
    finally:
        part.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('size', choices=DONORS)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--existing', type=Path)
    group.add_argument('--destination', type=Path)
    ap.add_argument('--variant', choices=('ridge', 'lora', 'lora_vision'), default=None,
                    help='Prepare and select an adapter (only saved after validation)')
    args = ap.parse_args()
    size = args.size
    variant = args.variant or selected_variant(size)
    if variant not in variants(size):
        ap.error(f'{variant} is not available for Qwen3.5 {size}')
    target = args.existing if args.existing is not None else args.destination / donor_path(size).name
    if args.existing is not None and (not target.is_file() or donor_size(target) != size):
        ap.error('Existing checkpoint missing or does not match selected donor size')
    from runtime.download_models import download
    BASE.mkdir(parents=True, exist_ok=True)
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        print('[PLATO] Reusing existing checkpoint:', target, flush=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        download('text_encoders/' + target.name, target.parent, repo='Comfy-Org/Qwen3.5')
    key = adapter_path(size, variant)
    if not key.is_file():
        download('qwen3.5/' + key.name, BASE, repo='Alissonerdx/TE-PK-Minimax-H3')
    for name in TOKENIZER_FILES:
        if not (TOKENIZER_DIR / name).is_file():
            download(name, TOKENIZER_DIR, repo='Qwen/Qwen3.5-2B')
    if variant != 'ridge':
        prepare_sink()
    validate_donor(target, variant)
    if args.variant is not None:
        save_variant(size, variant)
    print(f'[PLATO] Ready: {target} | adapter={variant} | {key.name}', flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
