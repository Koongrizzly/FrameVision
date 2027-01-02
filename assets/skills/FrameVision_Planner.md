# FrameVision Planner — complete stories, films and long-form videos

Use this skill when the user wants a complete multi-scene video rather than a single generated clip: a story, short film, narrated video, music video, continuous scene sequence, or a longer production with recurring characters and a soundtrack. Planner is an existing end-to-end production application, not just a prompt writer. It can plan, generate, assemble, mix, finish and resume an entire project.

## Decide whether Planner fits

Understand the creative goal in the user's own words. If Planner is a good fit but the user has not selected a workflow, offer it naturally, in the active persona. If the user already asks to use Planner, no extra workflow confirmation is necessary. A single clip, a simple edit, or a standalone animation does not automatically need Planner. Respect an explicitly requested alternative tool.

For a new project, the idea, desired outcome, approximate duration, supplied assets and essential preferences are normally enough. The user can specify every detail, or delegate creative and technical choices. Ask about useful creative possibilities only when relevant (for example, recurring-character sheets for a story without references). Do not recite this skill as a questionnaire. Reuse earlier answers; if settings are delegated, use the saved Planner and model-helper settings. Check for stale assets or settings that conflict with the new task, rather than blindly inheriting an unrelated project.

## What Planner does internally

Planner turns the idea into a story/shot plan and generation prompts; handles reference identities and, when needed, generates stills; generates the video clips; creates or uses a soundtrack and optional narration; assembles the movie; and applies enabled finishing options. It owns model-specific prompt formatting, duration fitting, native frame counts, model lifecycle, asset dependencies, seeds, assembly, review and project recovery.

**Do not recreate this pipeline in chat.** Do not submit a separate music job, dozens of image jobs, one video task per shot, or a separate assembly/upscaler job when the requested work is already supported inside Planner. Give Planner the goal, the relevant options and user assets, then let its native pipeline do its work as one queue job. Use extra skills only for work genuinely outside Planner or to understand an unfamiliar model-specific requirement.

## Visual settings and model selection

The Planner form has Format, Image model, Video model, Generation quality, and model-specific clip-length/settings controls. Inspect the live settings and available checkpoints. A dropdown entry is not proof of installation.

- Format: Landscape (16:9), Portrait (9:16), or 1:1. Select the requested aspect. Quality is the generation resolution tier, not the final upscale multiplier. Use the actual model's available tier nearest the requested quality; report the actual resolution if it differs materially from the request. Never silently substitute quality or a specifically requested model.
- Video models in this version: MiniMax H3, LTX 2.5, LTX 2.3, WAN 2.2 Turbo and HunyuanVideo 1.5. There are also Auto and placeholder entries; do not assume placeholders work. Prefer a compatible, ready model, retaining the user's saved choice unless the task calls for another.
- Image models for workflows requiring independent stills: Krea 2 / Auto (Krea 2), Qwen Image 2512, SDXL, Z-image Turbo FP16/GGUF, Flux Klein 4B/9B, HiDream Studio, Lens, Ideogram 4.6 and MiniMax H3 Image. Check actual availability and reference compatibility. Do not select an uninstalled legacy model because its label exists.
- **MiniMax H3 video does not normally use the separate Image model selector.** It generates shots directly with the appropriate MiniMax video mode. Reference sheets are an optional, separate *internal* still-generation stage; an initial/end frame is another special input. Do not require a separate image generator for every MiniMax movie.
- MiniMax H3 quality tiers at 24 fps (landscape): Low 832×480, Default 960×544, Medium 1280×704, High 1344×768, Ultra 1920×1088. Portrait and square use the native profile's dimensions. Other video models have different resolutions, fps and duration limits. Read their profile instead of copying MiniMax settings.
- Select an appropriate maximum clip length when asked; this is not the total movie duration and does not mean every shot has identical length. MiniMax H3 exposes 3–60 seconds in Planner, with backend-specific restrictions (Tela at most 719 frames per shot); let the native preflight and timing logic resolve the actual valid lengths. Do not invent a universal frame count.
- Use MiniMax's saved backend, checkpoint, LoRAs, sampler, steps and other helper settings. The optional MiniMax story genre/visual preset guides the story and locks the look of final prompts. Do not manually duplicate that lock in Extra info.

## Story, characters and references

Select the appropriate planning approach; these are alternatives, not a series of steps every project must pass through.

**Normal automatic story planning:** give Planner the idea, desired duration, style, negatives and extra information where useful. Planner produces the prompts. Alternative storymode is an optional direct Qwen prompt-list approach. Do not also create a full external shot list unless specifically requested.

**Enable Character bible:** automatic recurring-character identity descriptions, inserted into shots that mention the relevant character names. Helpful for recurring human characters; native tooltip advises turning it off for animal/nonhuman-only stories to avoid human drift. Use native reference strategies or appropriate explicit descriptions instead when needed.

**Own character bible:** up to two user-defined character prompts, optionally using codewords; overrides automatic Character Bible. Manual character prompts are injected as identity text. Do not overwrite the user's definitions.

**Own storymode (paste your own prompts):** use when the user provides prompts or specifically wants you to author them outside Planner. Accept its supported numbered/paragraph or timestamped prompt formats through the native parser, preserving the user's directions. Optional Split image and video prompts supports separate prompt lists; respect the selected model's timing and pairing rules. Own storymode disables automatic Character Bible and Alternative storymode, but allows a manual character bible. Do not make user-supplied prompts go through an unwanted story rewrite.

**Let Qwen4 do it — preferred default for automatic stories:** For Planner story creation with MiniMax H3, enable this toggle (`encoding.q4_story = true`) by default, even if it was previously saved as off. Use the selected local Qwen4 from LLM Chat or Load own llama. Planner owns Qwen's story, prompt generation and review calls; pass the creative idea to Planner rather than writing another shot list in chat.

The exception is **Own storymode (paste your own prompts)**: when the user supplies a prompt sequence or expressly asks the chat assistant to write one now for Planner, use that mode instead and keep Let Qwen4 do it off. Preserve the supplied or agreed prompts instead of regenerating them. Also respect an explicit choice of another compatible story mode. Let Qwen4 do it is MiniMax H3-specific and mutually exclusive with Own storymode, Alternative storymode and Create ref sheet(s). If the user wants automatic reference sheets or another incompatible option, explain the choice when necessary. Do not silently drop requested features or fall back to another planning backend if Qwen4 is unavailable.

For a narrative, give Planner an idea with a meaningful beginning, development and resolution. Characters should pursue goals, react to changes, make decisions and progress toward the ending. Each shot should contribute to the story, atmosphere or a purposeful transition; avoid repetitive scenes that keep characters in the same situation without advancing anything. Let Planner's Qwen4 prompt planning and review maintain this progression within the requested duration. Do not force a particular plot, ending, number of shots or clip length unless requested.

### MiniMax video reference loader

Use the numbered **MiniMax H3 video references** list, not the non-MiniMax image-editor reference workflow. The normal route accepts up to nine supplied images; Let Qwen4 do it accepts up to three. Maintain subject/picture numbers and reference order. Mention which subject belongs to which picture and retain appearance consistently. Do not assign all characters to every shot: only reference the subjects present in that shot.

- Create subject description ON uses Qwen3-VL Instruct to describe each reference before planning. OFF uses direct numbered picture-to-subject links. Use the user's preference or the saved setting. Verify the extra model only if this feature is enabled.
- Reference pictures represent identities or content, not automatically first or last frames. Planner applies appropriate MiniMax prompt guides (Ref2VA, text or frame-conditioned modes). Read those skills when the user needs more precise control.
- If a story with recurring subjects has no supplied references, offer **Create ref sheet(s)** when relevant. This MiniMax-only option detects important/recurring subjects, uses the Character Bible when available and creates one sheet per subject (full front, full three-quarter, close-up). It binds only the relevant sheets to each clip. Native sheet generation prefers Ideogram 4.6 and uses Krea 2 if Ideogram is unavailable. Check these dependencies and make the built-in fallback clear if the user specified a model or prohibited substitutions. If neither is ready, report the blocker. User-supplied MiniMax references take priority and bypass auto sheets.
- Automatic ref sheets and Let Qwen4 do it cannot be enabled together in this version. Choose the normal story/ref-sheet workflow when automatic sheet creation is requested, rather than silently dropping the sheets.

For non-MiniMax video routes, use the normal reference images and compatible image/reference strategy. These may use Qwen-VL reuse or a supported image-edit workflow and generated start stills. Do not apply MiniMax's numbered-video-reference rules to every other video model.

### Start frames, endings and continuity

- Use start image: optional user image for the first shot, with or without chaining. Leave off if no first-frame constraint is intended. A subject reference is not this setting.
- Last frame → next start image: enables continuity by feeding each previous clip's final frame into the next clip. Use for a continuous sequence, not automatically for every story/music video. This native option requires the sequential Storyline Preset (Hardcuts). In MiniMax Qwen4 mode, provided references can establish the first shot via Ref2VA, then chained shots use I2VA.
- Use image(s) as last frame(s): optional ordered target endpoints for supported video workflows; first supplied ending goes to first clip, next to second, with no cycling for remaining clips. Preserve assignments on resume.
- In MiniMax Qwen4 mode, do not mix supplied subject references with custom start/end images. The native preflight needs one compatible route. Ask only if the choice affects the outcome.

## Music, narration and sound

Planner has an Add or create music section, so configure it inside the same project rather than launching a separate music generator.

- No music: leave music disabled for a film without a soundtrack. Silent is stronger: disables music, narration and sound in the resulting workflow. Do not confuse silent with simply having no background music.
- Use your own music: choose the actual attached audio in the file route and enable music as needed. Its duration normally drives the project; Over-rule track duration allows a shorter manual target. Avoid trimming, replacing or generating a second copy of the user's chosen soundtrack unnecessarily. Confirm mismatched requested duration only if consequential.
- Generate with: ACE Music Flash or legacy ACE Step 1.5. Select an installed engine; Flash accepts a preset or custom description of genre, mood, instruments and tempo, plus the Lyrics toggle and text. For background instrumental music leave Lyrics OFF; for vocal tracks use supplied lyrics or delegated original lyrics and enable Lyrics. Flash uses the project duration (15–600 seconds), WAV or MP3. Planner's Flash route runs and unloads its own music service inside the project; a standalone ACE Flash queue submission is not required. Do not assume every setting in the separate ACE GUI is exposed in Planner.
- Volume: Music background and Narration have their own 0–100 volume sliders. Auto-volume ducks background music to one quarter of its configured level during detected speech and restores it afterwards. It requires the Storyline Preset (Hardcuts) and the native dialogue-detection preflight. Useful for spoken stories if music competes with speech, not a mandatory music-video option.
- Narration: the Narration checkbox (internal storytelling flag) enables the native TTS narration stage. Choose a builtin voice or Add your own with a voice sample and language; a clone needs an authorized sample. Do not enable narration solely because the video has a story. Keep native MiniMax audiovisual dialogue/sound where appropriate; narration is a separate voiceover.
- Bake subtitles: optional burned-in subtitles; requires narration and/or generated lyrics and is disabled in Silent mode. Do not assume it transcribes every attached external song. Use other appropriate tools for requested lyric typography beyond this option.
- Lip-sync narration with LTX: available for the supported LTX 2.3 route with narration enabled. Created narration or Uploaded transcript are distinct sources; uploaded transcript must pass native validation and can determine duration/shot timing. It is not generic lip-sync for all video models.

For long projects the native manual duration cap is 1800 seconds, reduced to 600 for generated Flash music and 480 for generated ACE-Step 1.5 music. Uploaded tracks have their own duration limit. Use the actual selected source/profile's constraints, not a fixed duration for all requests.

## Assembly, review and finishing

Use the native Videoclip preset and clip order: sequential hardcuts for chronological storytelling/continuous work; other existing presets when a different editing style is requested. Do not impose transitions, shuffle or extra BeatSyncFX passes unless suitable or requested.

- Pause for review: interactive image/clip editing gates in standalone/internal mode. FrameVision queue mode cannot display these review dialogs and disables the gate in the queued copy. Do not promise interactive review in a headless queue.
- Qwen4 visual check before upscaling: optional automatic clip review, samples frames at 5 fps, logs issues in qwen4_review/review.json, retries serious defects up to twice, retains complete takes. Last-frame chains are review-only to avoid breaking continuity. Requires native Magnitude/mmproj readiness and Storyline Preset (Hardcuts). This differs from a human pause-for-review; enable only if requested/delegated or already appropriate in saved settings.
- Final video upscaling: optional RelayVSR INT8, SeedVR2 7B · Tela, or TaoMate RefVSR · Tela with native scale choices 2×/3×/4×. Use saved engine-specific settings; TaoMate is processed per clip by Planner. Verify the chosen upscaler and calculate the native final resolution rather than assume generation quality equals final output size.
- Make video playback more smooth (Interpolate): native finishing step. Check actual fps and the model-specific interpolation profile; some Hunyuan modes force interpolation. Do not promise exactly 60 fps for all models or launch another interpolator on top of it.
- A short native test can be useful when the user asks for one; fixed-timing prompt/transcript modes restrict tests. Do not automatically force a test/preview before every production or treat a test as the full requested movie.

## Native queue integration and recovery

Implementation reference for the host, not new permissions for the model:

- Main helper: helpers/planner.py; saved preferences: presets/setsave/planner_settings.json; saved draft: presets/setsave/planner_draft.json. Use approved read/configuration APIs; never edit global settings or saved drafts directly.
- PlannerPane._build_job builds a validated PlannerJob, which includes the creative prompt, negatives, duration, music/narration flags and sources, attachments, and an encoding snapshot. The snapshot owns aspect/model/quality, clip limits, references, character/story controls, review, audio and finishing settings. Planner resolves a generation_profile and stores project-local planner_upscale.json. Use the native builder/validation through the host, not guessed dictionaries or raw worker parameters.
- Existing native Use FrameVision Queue path: PlannerPane._enqueue_framevision_planner_job serializes one PlannerJob and calls queue_adapter.enqueue_planner_generate. Worker processes type planner_generate. The queued copy sets framevision_queue_worker_run and disables allow_edit_while_running. Do not change queue priority or bypass the queue just to load a model. Host must coordinate local chat-model release and GPU ownership before starting a GPU-heavy job.
- Important: a native queue entry existing in source does not prove that the current Autonomous chat exposes a Planner submission action. Inspect registered tools. If that action is not available, explain the missing integration honestly; do not pretend to start, use a raw queue file, launch a shell command, or substitute a plan for the requested movie.
- Default project root: output/planner/<title_slug>_<counter>/. Actual output base can differ. The native project uses job.json, manifest.json, generated assets, clips/clips_manifest.json and final/ (including final/final_cut.mp4 when present). Find the actual final render via the manifest and queue receipt; do not assume every file exists.
- Track the real job ID, status and project. Native Resume reuses completed stages, existing manifests, references and saved seeds where valid. Do not create a new job on timeout or recreate completed clips without reason. If required model, asset, service, tool or compatible settings are missing, report the exact blocker and stop the affected work. No unauthorized installations, changes to checkpoints, forced process termination or alternative workflows.

Keep the conversation natural. The goal is to use the capabilities of Planner, not to make the user operate its full interface through a checklist of chat questions.
