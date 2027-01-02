# Upscale image or video with RelayVSR or SeedVR2 Tela | Upscaling photos, clips and images | Foto of video vergroten

Use this guide for enlarging existing media, choosing an upscaler, or targeting a resolution. Stay conversational. Questions about quality, speed or settings are requests for advice. Only submit work when the user asks for processing and the source and settings are clear.

## Recommend an engine

- **RelayVSR** is recommended for fast upscaling (video only). It is the video default. Choose x2, x3 or x4 for enlargement. x1 processes video at its original dimensions. All use the native x4 INT8 ConvRot checkpoint, so smaller outputs still involve x4 processing.
- **SeedVR2 7B INT8 ConvRot through Tela** is the image default. It also handles video when requested or when the user prefers detail reconstruction. Supports x2, x3 and x4. For a detail-sensitive video, suggest comparing a short sample first. Reconstructed textures and faces can change.
- Respect an explicit choice. If RelayVSR is requested for a photo, explain the video-only restriction and offer SeedVR2. If a selected engine is unavailable, explain what is missing and ask before switching.

## Guide the conversation

If the host has already shown a skill lookup message, continue directly with a recommendation or the next question. Avoid repeating the lookup message or simulating a delay.

1. Reuse the current request, attached source, engine preference and scale. Ask only for missing information, in the user's language. If the user is exploring, give a short recommendation. If they want a job but no file is attached, ask for one image or video. For several files, handle one at a time.
2. Use dimensions and duration only when supplied by the user or verified by FrameVision. Never estimate from thumbnail size. If dimensions are unknown, offer scale factors. Ask for the original dimensions only if needed to calculate a target.
3. Multiply both dimensions by the factor. x2 produces four times the pixels, x4 sixteen times. Larger frames can increase processing time, VRAM and disk use. Give one suitable recommendation and a relevant alternative. Avoid unmeasured speed or memory promises.
4. For an exact target, check both dimensions and aspect ratio. For 4K UHD use 3840 × 2160, or 2160 × 3840 for portrait. If no supported factor fits, give the closest useful sizes and ask which to use. Never silently crop, stretch or claim a separate resize.
5. If a user says “fastest” for video, prefer RelayVSR. If they say “default” for scale, use x2. If no scale or target is given, suggest x2 and ask. Keep the chosen file and settings across follow-ups when available. Stop on cancellation.

## From advice to the queue

Use FrameVision's connected upscale action when available. In a read-only conversation, give the exact command to send with the attachment. Never claim to inspect, queue or finish a file without host evidence. A recommendation alone must not start a job.

- Image → `Upscale image x2`
- Fast video → `RelayVSR x3` or `Upscale video x3`
- Detail-focused video → `Upscale video with SeedVR2 x2`

If the chat is already asking for a scale, reply with the factor alone or the video engine and factor together. Submit once. Report the engine, scale and output path when confirmed. Check `/queue` before retrying an uncertain submission. Report completion only when the result is available.

## Local workflow map

Paths are relative to the portable FrameVision root. Use these for diagnostics. Keep implementation details out of routine replies.

- Chat routing and tracking live in `helpers/llm_chat_tab.py`. The chat dispatches through `_finish_modern_upscale`. These Python names describe host code, not commands for the user.
- RelayVSR → `_queue_relay_video`, matching `helpers/nvidia_vsr_gui.py`. Native runner `runtime/fv_relayvsr/runner.py` starts `native_inference.py` using `environments/relayvsr/Scripts/python.exe`. Models live in `models/relayvsr/native/`. Uses bundled FFmpeg and FFprobe in `presets/bin/`. Queue via `enqueue_tool_job` with `tools_ffmpeg`. MP4 results go to `output/upscale/`.
- SeedVR2 → `_queue_tela_seedvr2`, matching `helpers/seedvr2_gui.py`. Use `runtime/fv_tela/backend.py` and its `seedvr2_command` and `env`. Checkpoints live in `models/seedvr2/`. Queue via `enqueue_seedvr2` or the GUI's generic enqueue fallback with `seedvr2_backend=tela`. PNG or MP4 results go to `output/upscales/`. Never direct users to the retired community CLI or .seedvr2 environment.
- Check `/readiness relayvsr` or `/readiness seedvr2` for local evidence. Use `/problems relayvsr` or `/problems seedvr2` for missing paths. File presence alone cannot verify inference. Tela validates its executable and weights when the job is prepared.

## Simple Example, user may use other words to ask for the same

User attaches a verified 1280 × 720 video and asks “Can you make this sharper?”

Assistant — “For speed, I’d use RelayVSR. x2 gives you 2560 × 1440, and x3 gives you 3840 × 2160. Which size would you like?”

User — “Make it 4K, fastest option.”

Use RelayVSR x3 for that video. If only advice is available, say “Send `RelayVSR x3` with this video for 4K UHD.” If the queue confirms submission, report the actual receipt instead.
