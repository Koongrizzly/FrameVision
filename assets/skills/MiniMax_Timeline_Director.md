# FrameVision • MiniMax Timeline Director

Load for connected shots, continuation, arranging existing clips, non-destructive edits, transitions, soundtrack mixing, low-resolution tests, HQ restart and assembly. Use the native Timeline Director project. A generic batch cannot represent all its edits. If the host exposes no Timeline action, give exact UI steps or a proposed edit list. Never claim an edit was applied from chat alone.

## Open and inspect

Open the requested project or create a new one only when needed. Confirm its name and folder before editing an automatically restored timeline. Save a separate revision before structural changes. Preserve locks, selected candidates, existing outputs and per-clip settings. Import current Generate settings only when intended.

For each affected block record its order, mode, predecessor, prompt, references, source file, selected take, generation FPS and frames, trim, speed, volume, outgoing transition and status. Check soundtrack placement and mix mode. Inspect neighboring blocks on both sides of an edit.

## Plan connected shots

- Choose New for a fresh composition, changed location or independent cut. Choose Continue when the next action requires the previous shot’s actual ending. Identify the intended predecessor and check its chosen output. A phrase like “same as before” cannot supply the source video.
- For continuation keep the project’s history, latent and audio settings. Check the controls currently available with references enabled. Verify the true source endpoint if the previous shot has an assembly trim. A trimmed preview may end earlier than the source used by generation.
- For new prompts load only the matching MiniMax guide listed in framevision-agents.md. Keep subject identities, wardrobe, props, screen direction and lighting consistent. Bind each reference to its actual role. Only include subjects present in this shot.
- After replacing, reordering or inserting a block, inspect dependent continuations through the next independent cut. Check the visible seam and audio. Preserve usable takes until the user chooses replacements.

## Edit without regenerating

Trim changes the visible source interval. The source MP4 and generation duration remain intact. Trim out is an endpoint in source seconds. If absent, use the source end. Use actual file duration when available. For positive playback speed:

    visible duration = (trim out − trim in) / speed
    next start = current start + visible duration − effective outgoing overlap
    total duration = sum of visible durations − sum of effective overlaps

Use the app’s effective overlaps because short clips may constrain the requested amount. The last clip has no outgoing overlap. Recheck downstream soundtrack cues, labels and lyrics after every timing change.

Example — A uses seconds 1–5 at normal speed. B uses 6 seconds at 1.5×. With a 0.5-second overlap, B starts at 3.5 seconds and the pair ends at 7.5 seconds. For a hard cut on a beat, set the outgoing overlap to zero and align the cut itself.

## Generate only the intended scope

| Goal | Native action |
|---|---|
| Fill gaps in an existing timeline | Generate all missing clips |
| Work on explicitly selected blocks | Generate selected clips only |
| Start a run at a chosen block and proceed onward | Start generate from selected block |
| Generate the complete sequence when requested | Generate all clips |

A stale clip has an existing take that may differ from the current plan. A missing clip has no usable output. Inspect stale takes before choosing to regenerate. Check pending and running jobs before resubmission. Use the native regeneration action for a deliberate replacement. Keep locked clips intact. If a necessary predecessor is missing or locked against the proposed change, explain the conflict.

For an approved draft test use Create low res test where available. Use the supported 384p preset if requested. For a final rerender use HQ restart only when a quality pass is requested. Check the persistent resolution override and per-clip exceptions before submitting. Cancel HQ restart for this clip is available in builds supporting local exceptions. Preserve the requested final quality.

## Sound and assembly

- Mix clip audio + soundtrack keeps both. Balance dialogue, environmental sound and added music. Check transitions for doubled sound.
- Clip audio only keeps the soundtrack in the project and ignores it on export.
- Soundtrack only mutes generated clip sound. Check that the added track covers the intended range.

Before Assemble Video confirm every visible block has a real, readable output, all intended audio files exist, and the destination is new. Stale output can still be assembled when accepted. Respect any stale-clip prompt. Reuse the native queue and track the job if available. Inspect first and last frames, transitions, audio balance and final duration. Report any unverified sections.

For a proposed edit list use one row per block with order, action, source, in/out, speed, overlap, expected start/end and audio choice. Label it as a plan. Never invent Timeline JSON fields or a command-line interface.
