# Ideogram 4.6 — image generation and image editing

Ideogram 4.6 is **one model for both text-to-image creation and image editing**. Both modes use the same selected GGUF checkpoint, text encoder and VAE. Choose the mode from the user's request; no separate edit checkpoint or engine is required. Do not classify it as creation-only.

## Prompt and references

- **Generate**: start with a natural-language description of the desired new image. No reference images are needed. Describe the subject, environment, composition, lighting, style, colors and any required text. Preserve exact spelling, capitalization and placement of text such as a logo, sign or poster title.
- **Edit**: use the supplied image(s) as ordered references. Describe the changes and what must remain unchanged, rather than describing an unrelated new scene. Preserve identity, composition, background, colors and existing text unless the user asks to change them. For multiple references identify their order and the role of each, e.g. "Use image 1 as the base; apply the jacket from image 2." Do not invent details of unseen images.
- Use direct natural-language prompts for both modes. No special JSON inside the image prompt, no other model's syntax, no unsupported control features. Do not assume old GUI references belong to this request. If the user requests an edit without an available image, ask for that image. A request to create an image does not require an attachment.

## Output settings

Read saved settings through the native adapter. Do not hardcode quality, quantization, steps, CFG or seed for every task. For unspecified dimensions, keep the saved resolution; for edits the native "Use first reference resolution for edits" option (on by default) uses the first reference's dimensions. If the user requests a specific size or aspect, pass both width and height: this overrides the first-reference-size setting for that job.

Common native presets: landscape 16:9 = 1280×720; portrait 9:16 = 720×1280; square 1:1 = 1024×1024; landscape 3:2 = 1536×1024; portrait 2:3 = 1024×1536. These are examples, not mandatory defaults. Other sizes and ratios are supported. Output dimensions align to multiples of 16, up to 4096 per side, maximum aspect ratio 6:1. Respect explicit dimensions when compatible; explain necessary alignment or limits rather than silently changing the requested aspect. Native manual controls start at 256 pixels; the queue adapter accepts 64–4096. Native steps 1–100, CFG 1–20; a fixed queue seed must be positive (zero means random to the worker).

## Queue action

Use the registered media action with model `ideogram46`, mode `generate` or `edit`, and `prompt` (string). The edit adapter uses the currently available attached images; preserve their order. Optional: `width` and `height` together, `steps`, `cfg`, `seed`, `quant` (`Q4_K_M` or `Q8_0`). Omit unspecified optional values. Use the selected saved offload setting. Do not submit a generation job with edit references or claim edit success before a real queue receipt.

Examples:
```json
{"model":"ideogram46","mode":"generate","prompt":"An art deco travel poster for Antwerp with the title ANTWERP in large gold lettering","width":720,"height":1280}
{"model":"ideogram46","mode":"edit","prompt":"Change the jacket to emerald green. Keep the person, pose, face, background, lighting and framing unchanged."}
```
Each line is a separate example job.

## Local integration

- Helper: `helpers/ideogram46.py`. Settings: `presets/setsave/ideogram46.json`.
- Runtime: `presets/bin/sd-cli.exe` (not a separate runtime/ideogram folder).
- Model folder: `models/ideogram4_gguf/`. Selected checkpoint: `ideogram_4.6-Q4_K_M.gguf` or `ideogram_4.6-Q8_0.gguf`. Common dependencies: `qwen3-vl-8b-instruct-q4_k_m.gguf`, `flux2-vae.safetensors`.
- The same native queue integration handles both modes. Check selected checkpoint, dependencies, and runtime first; a folder alone is not proof of readiness. Report a real missing dependency and stop rather than install, change quantization, or choose another model without permission. Use real queue status and output paths when reporting results.
