# ACE Flash — music creation, genre presets and lyrics

Use ACE Music V1 Flash for original music: instrumental tracks or songs with vocals. Choose the style, arrangement and duration from the user's brief. If creative choices are delegated, decide yourself rather than ask for every field. This is not a music-video workflow unless the user requests one.

## Build the song

- **Description / caption:** describe genre and subgenre, tempo, instruments, groove, mood, arrangement, energy changes, vocal type and production sound in natural language. The genre label alone does not set the sound.
- **Lyrics:** use the exact user-supplied words, or write original lyrics in the requested language. Size verses and choruses for the requested duration, using separate lines and section markers such as `[Verse]`, `[Chorus]`, `[Bridge]` and `[Outro]`. Keep arrangement instructions in the caption, not the sung text. For an instrumental set instrumental true, leave lyrics empty and use "instrumental, no vocals" in the caption. Do not accidentally reuse saved lyrics for a new song. For vocals set instrumental false and provide nonempty lyrics.
- **Duration:** convert minutes to whole seconds. The currently registered music action accepts 15–600 seconds. Do not silently clamp. Native GUI duration Auto is 0, but the queue action needs a positive duration. Use the user's length, a selected preset's length or a sensible creative length when delegated.
- Optional musical choices: BPM (native GUI 1–400, 0 means Auto), language, keyscale and timesignature. Use requested values or real preset values. Otherwise omit optional overrides and use the panel's saved settings. Do not impose one fixed BPM, genre, language, steps or CFG on every song.

## Genre and lyrics libraries

ACE has its own Preset Manager and Lyrics Manager. The native helper handles migration from legacy ACE-Step presets; do not migrate or edit the preset files yourself.

- Genre/subgenre library: `presets/setsave/aceflashpresets/flash_presetmanager.json`. Its version-1 format contains `genres[genre].subgenres[subgenre]`. The entry has `prompt`, optional `instrumental`, `duration` and a `musical` object with `bpm`, `keyscale`, `language`, `timesignature`, `duration`. Nested musical duration overrides the top-level duration when applying the preset. The native GUI includes genres such as EDM (Progressive House, Deep House), Rock (Alt Rock) and Reggae (Roots Reggae); user libraries may differ.
- Saved lyrics library: `presets/setsave/aceflashpresets/flash_lyrics.json`, with entries under `lyrics[name]` containing the actual text. Selecting a genre preset does not select lyrics.
- When the user requests a saved preset or grants you freedom to choose one, inspect the real library if the host offers read access. Use its actual description and musical values, then apply explicit user changes on top. Pass the selected subgenre as the genre label (or main genre when appropriate). Never claim a preset was loaded merely because you recognize its name. If a specifically requested saved preset or saved lyric cannot be read, ask for its contents or for the user to select it in the GUI. If no saved preset is required, create a matching description yourself.
- The genre label also names/categorizes the output; submitting a genre string does not automatically look up the preset. The skill describes the local schemas, not a new file-reading tool.

## Submit through the real queue

Use the registered media action with model `aceflash`, mode `music`, `caption` (string), `genre` (string), `duration` (integer seconds), `instrumental` (boolean), `lyrics` (string; empty for instrumental). Optional overrides supported by the music route include `bpm` (integer), `language`, `keyscale`, `timesignature` (strings) and `seed`. Omit unspecified optional arguments. Advanced inference settings come from the saved GUI settings rather than copying parameters from another engine. Current ACE queue bridge uses saved steps and CFG.

Example, for a requested 2-minute instrumental deep-house track:
```json
{"model":"aceflash","mode":"music","caption":"Deep house, rolling warm bass, muted chords, spacious percussion, smooth evolving groove, instrumental, no vocals","genre":"Deep House","duration":120,"instrumental":true,"lyrics":""}
```

Check the actual receipt and output; do not claim success merely for generating lyrics or a prompt.

## Native integration and limits

- GUI: `helpers/ace_music_gui.py`; settings: `presets/setsave/ace_music.json`; runtime: `runtime/fv_ace_music/acemusic.exe`; default model folder: `models/ace_music_v1_flash` (saved model path may differ). Default output: `output/audio/ace_music/` unless saved settings specify another destination.
- The native GUI also supports score modes, multiple takes, streaming previews, and, with compatible versions/models, extend/replace/insert/remove/retake/rerender (`helpers/ace_flash_edit.py`), audio references and remix. An extension's target duration means the total finished duration, not added seconds. These are native capabilities, not automatically available through the current new-song Autonomous adapter. Check registered actions before offering execution. Do not force a new recording when the user requested an edit or extension.
- If the required runtime/model/action is unavailable, report the blocker. No automatic installs, repairs, model swaps or workaround workflows.
