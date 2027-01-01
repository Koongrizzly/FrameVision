FRAMEVISION  /  BLOODMOTION  /  PRODUCTION

Close FrameVision and extract the ZIP at the FrameVision root. This version
uses the supplied helpers/production_tab.py as its base. Back up that file
before extraction if you have edited it since. Run
presets/extra_env/Install_BloodMotion.cmd once with FrameVision closed.
It verifies the installed engine, downloads only if missing or broken,
and removes the previous marked toolbar block from helpers/llm_chat_tab.py
after making a backup. No changes are made to your saved chat settings.

Open Production > BloodMotion or run presets/extra_env/Start_BloodMotion.cmd
directly. The same independent widget works in both places. No Chat window
or separate model downloads required. Select the backend, browse to a GGUF
if needed, then click Load or Create scene. The helper uses FrameVision's
existing magnitude_backend and fv_gpu_handoff modules. The first launch
uses saved model preferences if available. Settings lets you select the
llama-server executable and adjust context and reply limits.

Unload any other GPU model before loading here. Unload when done to free
VRAM for the queue. Switching tools pauses preview and keeps the model.
Model requests and renders are direct operations outside the worker queue.
Stop requests are cooperative for inference and loading. A running backend
call may need to return before cancellation takes effect.

Example prompt
A side-view cut-paper ocean scene at dusk. A small red fishing boat pitches
over three layered waves. A whale rises, blows a fountain of droplets and
dives under the boat. Keep the horizon steady, with no text.

Replace the prompt with a change, e.g. "Keep the timing, change the sky
to night and add a lighthouse beam." Click Revise. Use Render for final
export. Adjusting duration changes the cut point. Ask for a revision to
retime the actual motion. Resolution changes fit the scene into the frame.

For complex scenes try a 16K context and 8K output on a compatible model.
The timing line retains generation time through exports. Active time sums
the current generation, any automatic load and most recent render, excluding
idle editing time. Token counts are shown when reported by the backend.
Use trusted inline SVG and CSS. Scripted and external assets and audio are
not supported. Preview uses Qt Multimedia or the Windows player.

The engine is BloodMotion 0.5.0 Windows x64, downloaded from the official
bikinmotion/bloodmotion GitHub release. First installation requires internet.
FrameVision's FFmpeg is used for final exports. Draft MP4 works without it.

helpers/bloodmotion.py                     native PySide6 window
presets/extra_env/bloodmotion_install.py   installer and repair
presets/bin/bloodmotion/                   renderer and its bundled files
assets/skills/bloodmotion.md              local prompt guide
presets/setsave/bloodmotion.json           settings
presets/setsave/bloodmotion_backups/       previous chat helper versions
output/bloodmotion/                        latest.json and dated projects
logs/bloodmotion_install.log               installer and test results
logs/bloodmotion.log                       generation and render diagnostics

helpers/bloodmotion_model.py               standalone inference
presets/setsave/bloodmotion_model.json     BloodMotion model preferences
logs/bloodmotion_llama.log                 llama.cpp process output
output/bloodmotion/<run>/timings.json      timings for each successful export
