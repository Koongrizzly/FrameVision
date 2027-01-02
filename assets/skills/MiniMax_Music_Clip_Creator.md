# FrameVision • MiniMax Music Clip Creator

Use for new MiniMax H3 footage synchronized to a supplied song. The master drives the edit. Preserve its performance and timing. For lyrics or beat effects on existing footage, use BeatSyncFX. For purely procedural visuals, use BloodMotion when requested. Respect an explicitly chosen engine.

## Choose a route before launching

- **Advice or planning only** — return the brief, proposed cuts and reference assignments. Never start the one-click workflow for a preview of the plan.
- **New video with review or mixed roles** — use the native Music Clip Creator editor. Inspect the shot list before generation. If the editor is unavailable to you, give the user the prepared plan and precise next step.
- **New video through Agent chat** — use the wizard below only when its launcher can carry all required settings. Completing the wizard can queue the whole production.
- **Existing work** — load the correct project first. Check minimax_music_project.json, the source track, project ID, output directory, raw_clips, audio_chunks, chosen takes and active queue jobs. Keep the existing timeline unless the user asks for new timing. Reopening the new-project wizard can trigger fresh analysis and planning.

A skill is operating guidance. Only use registered actions exposed in this session. Keep installation, repair and model management with the human user. Never invent a CLI, queue payload or project schema.

## Preflight

Identify the master track, desired range, idea, style, director mode, aspect, maximum generation length, backend and reference intent. In Qwen mode, accept a short idea. Leave unspecified locations and camera moves blank for Qwen. Reference purpose details are optional. Keep existing project settings for unspecified choices. Check the requested checkpoint, LoRAs, local FFmpeg, queue and any required transcription or Director model before launch.

- **Comfy** supports ordinary images or a separate RefPacks or RefMods mode. Verify the MiniMax environment and Ref2VA launcher.
- **Tela** uses ordinary image references only. Check the music project's Tela settings, including Spark, effective Ref2VA checkpoint, steps, CFG, shifts and LoRAs. The helper uses Euler and requires both dimensions divisible by 32 and frames of the form 17k+5. If Turbo LoRA is empty, auto-selection may still activate Pika. Check the effective settings before promising a LoRA-free run.
- A missing hybrid checkpoint can trigger automatic fallback to normal Ref2VA. With Qwen off, the standard Director may fall back to deterministic prompts. Missing Whisper can open a download dialog. If a required choice cannot be honored, stop before one-click generation. Never approve a download, substitute an engine or accept fallback on behalf of the user. If a fallback already occurred, report it and identify affected jobs.

## Let Qwen LLM do it

Use **Project → Creative brief → Let Qwen LLM do it** before planning. The checkbox is `check_qwen_director`. The saved project field is `qwen_director` (boolean, default `false`). Check the actual state because saved settings can carry over.

- Turn it on when the user asks for Qwen4 direction or delegates the story, scene progression or dance choreography to the LLM. Turn it off for the standard workflow. Otherwise retain the current setting. Off still allows the standard Planner-configured Music Director.
- When a registered action supports project settings, set `qwen_director` to the requested boolean and verify it in the active project before launch. The two Auto Fill switches control separate fields. Neither enables Qwen4 direction.
- For Qwen4, check for a complete local GGUF including all shards. The helper prefers an enabled Planner **Load own llama** Qwen4 selection, then LLM Chat’s selection, then a single discoverable Qwen4 model. If several models match, have the user select one. The helper tries Magnitude first and can use llama.cpp on startup failure. Wait for running queue work to finish. If Magnitude is already running, ask the user to unload it before planning.

### Interpret location and camera choices independently

| Input with Qwen on | Auto Fill for that field | What to do |
|---|---|---|
| Blank | Either | Let Qwen supply the setting or camera treatment. Leave the field empty. |
| Supplied | Off | Keep the user’s choice. The helper rotates a list of options by shot. |
| Supplied | On | Treat the choices as guidance and allow Qwen to expand them. |

Use **Auto Fill locations with LLM** (`auto_fill_locations`) and **Auto Fill camera / effects with LLM** (`auto_fill_camera`) only as requested. For a strict instruction such as “keep the camera still”, enter “locked-off tripod” and turn camera Auto Fill off. A selected background reference can determine the location. Resolve conflicts with the brief before rendering.

### Direct the performance

Put the creative intent in **Main idea / story**. Preserve supplied style, roles and constraints. For a story, describe a visible setup, change and payoff. For a dance video, specify the genre and a signature move that develops across the song. Keep pure performance free of an invented subplot.

Qwen plans the overall concept, then shot events and detailed directions. It receives detected accents, section labels, available lyrics and shot timings. Check that the key action lands inside the visible edit after trimming. Look for planted feet, believable weight transfer, recovery and room in frame for footwork. Check adjacent clips for repetitive movement even after automatic duplicate checks. The native builder handles H3 syntax, subject numbering and audio rules.

**Example request**

> Let Qwen direct a house video. A dancer rehearses a heel pivot alone, then the whole crew echoes it at the final drop. Keep the warehouse throughout. Choose the camera moves. Show me the plan first.

Enable Qwen, enter the warehouse as the location with location Auto Fill off, leave camera blank and use **Create / rebuild shot plan**. Stop for review before generation.

## Ordinary image references

Build a ledger in attachment order with unique name, file, enabled state, role, description and intended shots. The helper resolves shot references by name. Duplicate stems can select the wrong image. Verify each file and assign distinct names. In the native table, changing one selected row's role can change all selected rows. Select only the intended group.

| Exact role | How to use it |
|---|---|
| Character | A recurring performer. Identify distinctive face, hair, outfit and role. |
| Background / Location | The environment only. Preserve recognizable structure and spatial layout. |
| Object / Prop | An item used in the action. Specify scale, material and who handles it. |
| Style / Mood | Lighting, palette or visual treatment. Avoid importing people from the style image. |
| Picture / Composition anchor | Framing and spatial arrangement. Gets a Picture label only. |
| Other | A distinct referenced subject with an explicit purpose that fits none of the above. |

The default background-removal option applies to Character and Object / Prop. A misclassified location can therefore lose its scenery. Inspect the prepared assets before retrying an identity problem. The row Save button writes a description beside the original asset in a JSON sidecar. Use project descriptions unless the user wants a reusable change.

### Numbering example

Number pictures from one in the actual selected order for each shot. Number subjects separately, skipping composition anchors. A location can have a Subject number without being a performer.

| Selected input | Binding |
|---|---|
| 1. Framing sketch | <Picture 1> only |
| 2. Singer Mara | <Subject 1> from <Picture 2> |
| 3. Empty dock | <Subject 2> from <Picture 3> |
| 4. Red suitcase | <Subject 3> from <Picture 4> |

Direct Mara to pick up the suitcase on the dock using the sketch's framing. Only Mara performs. If the sketch is omitted in another shot, recompute picture numbers. Let the native prompt builder emit definitions. Consult Ref2VA_References.md for individual prompt grammar. Preserve the music helper's audio and scene sections.

### Choose the assignment policy

- **Director selection** — leave Fixed cast and randomization off for shot-specific appearances. Verify the resulting reference_names and prompt after planning. For a solo shot, exclude unrelated performers from the actual inputs as well as the text.
- **Fixed cast** — overrides Director selection and ordinary randomization. Keeps enabled non-location references in order, reserving one slot if locations exist. Rotates one location by shot index. Use for an ensemble present throughout. Avoid this for alternating solo performers.
- **Randomize reference characters per clip** — overrides Director choices. Normally selects one or two characters, subject to available slots. Use only when rotation is intended.
- **Use only 1 ref per role per clip** — with randomization and Fixed cast off, cycles a representative of each enabled role. Use for varied performers, locations and props.
- **Unlimited random refs** — available with randomization. Expands the project pool and permits folder input. The shuffled character deck cycles before repeating. The per-shot limit remains nine ordinary images. The standard pool considers the first nine project entries, so check disabled rows and ordering.
- **Help avoid duplicates** cleans repeated reference wording. It cannot guarantee that a generated image contains exactly one person.

For Comfy advanced references, choose RefPacks or RefMods, add paths or use Restore from Generation, then Validate. Ordinary images stay separate. Check RefPack automatic outfit or RefMod Qwen vision when relevant. Rebuild prompts after changes. Old hand-written Picture or Subject IDs may conflict with the new cast and be rejected.

## Plan the song

1. **Analyze track** for energy, estimated beats and sections. Listen or inspect supplied timing where possible. Label estimates honestly. BPM alone cannot locate a drop.
2. **Choose timing.** Dance / beat-priority timing takes precedence when a usable grid exists. Otherwise Use Whisper lyrics for shot timing prefers feasible phrase endings when lyrics are loaded. The remaining path uses beat and energy timing. For instrumentals, Treat as instrumental clears lyrics. Also disable Whisper timing to avoid a fresh transcription during one-click creation.
3. **Choose performance separately.** Dance action in instrumental clips adds movement direction to lyric-free shots. Leave it off for a narrative unless requested. Generate visible lyric subtitles is independent of transcription and off by default. For precise editable words, leave generated subtitles off and add them with BeatSyncFX after assembly.
4. **Create / rebuild shot plan** for a new project or changed timing, song or boundaries. This builds the timing first, then calls the selected Director. Inspect the shot list, reference assignments, lyrics and cuts. One render can contain internal visual changes.
5. **Rebuild H3 Ref2VA prompts** to keep existing shot timing. With Qwen on, this requests fresh creative directions for all existing shots. With Qwen off, it recompiles saved directions without a new LLM pass and can reroll random references. Both paths replace manual prompt edits and may change assignments. Save accepted work first. For one correction, edit the selected prompt directly.
6. Changing the checkbox alone leaves existing prompts and renders intact. To apply Qwen to an existing timeline, enable it and rebuild prompts. To keep approved prompts, generate the selected or missing shots directly. Rebuilding prompts does not rerender existing takes or update jobs already queued.

For a proposed shot list give shot ID, visible start/end, lyric or cue, action, camera, selected references and generation frames. If audio analysis is unavailable, mark timing provisional. Keep plans separate from actual queued work.

## Generation time versus visible time

This helper uses 24 FPS. Its music slider offers 73, 90, 107, 124 and successive increments of 17 through 396 frames. The maximum applies to raw generation. Padding reduces the available visible duration. Use the actual project settings. Default head and tail padding are 0.35 and 0.45 seconds.

    generation_start = max(0, edit_start − head_padding)
    trim_in = edit_start − generation_start
    required_seconds = trim_in + (edit_end − edit_start) + tail_padding
    generation_seconds = supported_frames / 24

Choose the smallest supported frame count covering required_seconds within the cap. Split or replan if it cannot fit. The helper extracts a stereo 32 kHz WAV from generation_start for generation_seconds. The last slice may end at the song boundary. Use each shot's matching audio for performance. Preserve the exact source-audio intent. A voice-style reference alone cannot lock the performance.

**Example.** A visible cut from 10.000 to 15.000 seconds starts generation at 9.650. With default padding it needs 5.800 seconds. At a cap of at least 141 frames, choose 141 frames (5.875 s). Trim 0.350 s from the front and retain 120 frames. The next visible cut still starts at 15.000. At a 124-frame cap, the padded shot does not fit.

## Queue, recover and verify

- **Generate selected shot** processes the first selected review row. Use for a targeted retry. **Generate all missing shots** rescans outputs and includes failed shots. Check pending and running jobs first. Keep accepted takes and verify the selected replacement.
- **Create video clip** runs the selected Director automatically. With Qwen enabled, failed blueprint or shot-list batches can use intermediate fallback material. If the model cannot start or a final direction remains invalid after retries, planning stops before new shots are queued. Report the error and check the existing plan. Keep Qwen enabled for a retry unless the user chooses the standard workflow.
- One-click queue mode analyzes, optionally transcribes, plans and queues missing shots. Assembly waits for outputs. With all outputs present it can queue assembly immediately. Check status before pressing **Assemble final music video** again.
- Assembly rounds shared absolute boundaries once at 24 FPS. A gap or overlap exceeding one frame can stop assembly. Inspect edit boundaries and raw clip lengths. Never hide drift by stretching the entire video.
- The final MP4 uses the original master as its only audio source, encoded to AAC at 256 kbps. Generated clip audio is discarded. Optional Lanczos 2× scales the video. The normal destination ends in _minimax_music_video.mp4 and can be overwritten on reassembly. Preserve an existing export before a new revision.
- Verify duration, first and last shots, key transitions and at least one late vocal or beat cue. Report which checks actually ran, the selected output and any unresolved issues.

## Agent chat in the supplied build

With one local audio attachment, a user can start with this message:

> Use Music Clip Creator with MiniMax H3. Idea: A night courier follows a trail of lights through a sleeping port.

For a Qwen request, verify that the launcher can set and confirm `qwen_director` before completing the wizard. If it cannot, use the native editor or guide the user to the checkbox and the correct planning button. Do not claim that typing “Qwen” in the idea enables it. If chat itself occupies Magnitude, prepare the brief and explain how to release the model before starting in the editor.

For the standard wizard, answer the separate style, location and camera prompts. The wizard accepts “default” or “surprise me” for creative choices. MiniMax accepts up to nine attached images and asks for reference purpose. Licon MSR belongs to LTX.

**Launcher limitation.** The supplied fv_assistant_router.py creates every attached MiniMax image as Character. A purpose sentence does not change that role. Use the native reference editor for mixed roles before starting generation. If the host lacks that access, explain the limitation and pause. Do not send all images as performers.

“Open project”, “generate missing clips”, “resume” and “assemble final video” target the latest live assistant-created Music Clip Creator window. Verify ownership before using them. After a restart or when several projects are open, identify the correct saved project explicitly.
