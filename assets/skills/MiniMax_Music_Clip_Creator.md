# FrameVision • MiniMax Music Clip Creator

Use when the user wants new MiniMax H3 footage planned against an existing master song. Preserve the master, timing and requested engine. For an existing video needing only typography or effects, use BeatSyncFX. For a procedural visualizer use BloodMotion when requested. A Music Clip Creator project owns its own shot list and settings. Do not convert it to a generic batch.

## Choose a safe starting point

For an existing project, reopen the correct native project first. Verify the master file, shot list, accepted takes and outstanding queue entries. Do not start a new wizard to resume existing work.

For a new project collect the track, idea, style/theme, locations/world, camera choreography and reference decision. Determine whether lyrics, performance, instrumental visuals or a narrative should drive the edit. Respect any maximum shot duration, aspect ratio, model settings and review requirements. Avoid reusing creative text from an unrelated project.

### Desktop Agent workflow

A user can attach a single local song and begin with this example:

> Use Music Clip Creator with MiniMax H3. Idea: A night courier follows a trail of lights through a sleeping port.

The wizard reads the first attached audio file. With multiple possible masters establish the correct one before starting. The idea field can consume everything after its label. Supply later answers at the corresponding prompts. Example answers:

- Style/theme — Blue-hour realism with warm sodium lamps.
- Locations/world — Ferry landing, empty quay, harbor control room.
- Camera choreography — Long tracking shots in the verse, closer handheld shots at the drop.
- References — Answer yes or no. If yes, attach up to nine images and send “use these” when prompted. Then describe each reference’s purpose. Use “default” or “skip” for optional reference details only when appropriate.

The wizard accepts “default” or “surprise me” for creative brief fields. These choices do not authorize a model change. Licon MSR questions belong to LTX. If they appear during a MiniMax request, check the selected engine.

Completing the wizard can launch generation immediately. For planning or approval-only requests, return the proposed shot list and wait. If the user must inspect settings or reference roles before generation, use the native editor when available.

## Bind references before launch

The supplied chat launcher initializes every MiniMax image as Character, even if a text description calls it scenery. For a mixed set, verify roles in the native editor before generation. If the available action cannot enforce the requested roles, pause and report that limitation. Do not silently drop references or promise the description alone will fix the assignment.

Keep a numbered reference ledger with filename, subject, role, wardrobe and allowed shots. Respect fixed assignments and the user's randomization setting. Never rotate a background into a performer slot. In each shot bind only the visible subjects and required scenery. Renumber according to the actual local reference order. For example, a solo shot of performer B should not carry performer A’s portrait merely because both appear in the chorus. Use Ref2VA_References.md when authoring reference prompts.

## Plan from the master

1. Check duration, usable audio, project FPS and analysis results. Use the actual section boundaries, beats, pauses, vocal entrances and energy changes. BPM alone cannot locate a drop. Mark unverified timing as provisional.
2. For vocal work use supplied words or available approved transcription. Check timing against the recording. Keep instrumental mode when words are irrelevant. If required transcription is unavailable, report the missing component.
3. Review Director / Shot List. Give each shot one readable action, a framing choice and a clear end state. Use longer holds for sustained phrases and tighter cuts where the arrangement changes. Maintain a recognizable visual motif without repeating the same shot.
4. Record each shot’s ID, absolute source interval, intended visual, references, generation frame count, trim, job ID, selected output and review status. Keep native project data authoritative. A planning table is not import JSON.

## Protect sync

For exact performance use the native per-shot audio excerpt starting at the intended master position. Preserve original vocals and music. Voice or style reference allows new speech and does not guarantee exact playback. For a supported Ref2VA exact-audio workflow, fully_copy means the supplied excerpt is the complete target audio. Never invent lock parameters or attach the whole song to every shot.

Use shared absolute boundaries. For a constant FPS timeline, round each cut time multiplied by FPS once. Subtract adjacent boundary frames to obtain visible shot lengths. Never repeatedly add individually rounded durations. The native supported generation length may be longer than the visible span. Keep generation time and final trim separate. Do not shift the following shot by excess frames.

Example at 24 FPS — A shot covering 10.000–15.000 seconds occupies frames 240 through 359. If the native generator uses 124 frames, retain 120 visible frames and trim four excess frames during assembly. Start the next shot at frame 360, exactly 15.000 seconds. If the requested maximum also limits generation, choose a supported shorter length and replan the boundaries. Never exceed a hard limit silently.

## Continue and export

Use the shared queue when available. Verify the receipt and actual project association. In the supplied desktop chat, “open project”, “generate missing clips”, “resume” and “assemble final video” target the latest live assistant-created Music Clip Creator window. Confirm that it owns the intended job before using a follow-up. After restart or with several windows open, verify the project in the native UI. Never assume a bare “resume” selects a particular saved project.

Check pending and running jobs before retrying. Preserve accepted shots. If a render is short, missing or broken, identify its exact range and fix only that shot within the authorized retry budget. If MiniMax is unavailable, save progress and report the blocker. No automatic installation or engine substitution.

Before assembly verify complete coverage of the requested range, no accidental gaps, no duplicated frames at cuts and a usable selected take for every shot. Trim to the planned ranges. Use the original master once for final audio. Mute generated clip audio unless the user requested a mix. Check the beginning, a middle vocal or beat cue, the last phrase and total duration for drift. Report actual checks and unresolved issues. For lyrics or beat overlays, pass the verified export and original timing to BeatSyncFX after assembly.
