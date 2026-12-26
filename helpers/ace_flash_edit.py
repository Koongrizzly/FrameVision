"""ACE Flash 0.4.1 editing contract. No Qt or worker dependencies."""
import math
from pathlib import Path
from queue import Queue, Empty
from threading import Thread
from urllib.parse import quote

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".aac"}
OPERATIONS = {"extend", "replace", "insert", "remove", "retake", "rerender"}


class RetakeRejected(RuntimeError):
    """The service explicitly rejected the editing request with HTTP 400."""


def _bad_request(exc):
    return (getattr(exc, "code", None) == 400
            or getattr(exc.__cause__, "code", None) == 400
            or str(exc).startswith("HTTP Error 400:"))


def _positive_number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value > 0:
            return float(value)
    return None


def _committed_duration(base, route, call, check, session, diagnostic):
    """Prefer committed PCM samples over display duration and encoded padding."""
    seconds = _positive_number((session.get("song") or {}).get("seconds"))
    samples = None
    seq = 0
    try:
        for _ in range(500):
            check()
            page = call(base, route + "/events?since=" + str(seq), timeout=15)
            events = page.get("events") or []
            for event in events:
                if event.get("event") == "audio":
                    rate = _positive_number(event.get("sample_rate")) or 48000
                    end = _positive_number(event.get("end"))
                    if end:
                        samples = end / rate
                elif event.get("event") == "status" and event.get("status") == "complete":
                    count = _positive_number(event.get("samples"))
                    if count:
                        samples = count / 48000
            if len(events) < 256:
                break
            new = events[-1]["seq"]
            if new <= seq:
                raise RuntimeError("ACE returned a non-advancing event cursor.")
            seq = new
        else:
            raise RuntimeError("ACE event history exceeded the lookup limit.")
    except Exception as exc:
        # Older services may not expose events for an imported recording.
        # Do not swallow cancellation or trust a partial event history.
        check()
        samples = None
        if diagnostic:
            diagnostic("ACE committed audio events unavailable: " + str(exc))
    return samples, seconds


def _continue_request(base, route, call, check, body, source_duration, diagnostic):
    """Retry only an explicit cut-outside-audio rejection, never a timeout.
    Back off by at most 640 ms on ACE's 80 ms continuation grid.
    """
    initial = body["seconds"]
    # A supported end cut may already succeed at the exact source duration.
    # Preserve it on the first attempt instead of trimming good recordings.
    tick = math.floor(initial / 0.08 + 1e-8)
    attempts = [initial]
    for i in range(9):
        candidate = round((tick - i) * 0.08, 2)
        if candidate < 0.08 or source_duration - candidate > 0.640001:
            break
        if candidate < initial - 1e-6 and candidate not in attempts:
            attempts.append(candidate)
    for i, cut in enumerate(attempts):
        check()
        body["seconds"] = cut
        if i and diagnostic:
            diagnostic(f"ACE rejected end cut; retrying at {cut:.5f}s "
                       f"({source_duration-cut:.5f}s before measured end).")
        try:
            return call(base, route + "/retake", body, 120)
        except Exception as exc:
            check()
            if not _bad_request(exc):
                raise
            if "cut is outside the committed audio" not in str(exc).lower() or i == len(attempts)-1:
                raise RetakeRejected(str(exc)) from exc


def source_stamp(p):
    p = Path(p)
    if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
        raise ValueError("Select an existing audio recording.")
    st = p.stat()
    if not 0 < st.st_size <= 300 * 1024**2:
        raise ValueError("Audio must be nonempty and at most 300 MB.")
    return [st.st_size, st.st_mtime_ns]


def number(value, name):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("Invalid " + name)
    return v


def edit_body(edit, seed, duration):
    """Build only documented /retake fields; never include unrelated Create options."""
    op = edit["operation"]
    if op not in OPERATIONS:
        raise ValueError("Unknown editing operation.")
    total = number(duration, "source length")
    if not 0.08 <= total <= 600.001:
        raise ValueError("Source must be between 0.08 and 600 seconds.")
    total = min(600.0, total)
    start = number(edit.get("start", 0), "start")
    end = number(edit.get("end", 0), "end")
    length = number(edit.get("length", 0), "length")
    if not 0 <= start <= 600 or not 0 <= end <= 600 or not 0 <= length <= 600:
        raise ValueError("Edit times must be between 0 and 600 seconds.")
    # File encoders can add a few milliseconds. Clamp only tiny end discrepancies.
    if abs(start-total) <= 0.08:
        start = total
    if abs(end-total) <= 0.08:
        end = total
    body = {"seed": int(seed)}
    if op == "rerender":
        strength = number(edit.get("strength", 1), "variation strength")
        if not 0 < strength <= 1:
            raise ValueError("Variation strength must be above 0 and at most 1.")
        body.update(rerender=True, strength=strength)
    elif op == "retake":
        if not 0.08 <= start <= total-0.08:
            raise ValueError("Retake needs at least 0.08 seconds of context and a point before the end.")
        body["seconds"] = start
    elif op == "extend" and edit.get("extend_mode", "fixed") in ("auto", "target"):
        # Native Continue (audio Retake): no section endpoint or exact length.
        # With no override ACE inherits the source settings, as in its WebUI.
        if not 0.08 <= total <= 599.92:
            raise ValueError("The source must leave room for continuation within 600 seconds.")
        body["seconds"] = total
        if edit["extend_mode"] == "target":
            target = number(edit.get("target_duration"), "target total duration")
            if not total + 0.08 <= target <= 600:
                raise ValueError("Target total duration must exceed the source duration by at least 0.08 seconds and be at most 600.")
            # Official upstream PR #94: target conditions the LM; cap prevents
            # inherited limits from truncating the request. EOS may end sooner.
            body.update(duration=target, max_duration=target)
    elif op in ("extend", "insert"):
        if op == "extend" and edit.get("extend_mode", "fixed") != "fixed":
            raise ValueError("Unknown extension mode.")
        pos = total if op == "extend" else start
        # The API rounds to 80 ms. Use the actual end for append.
        if not 0.08 <= pos <= total or length < 0.08 or total + length > 600.001:
            raise ValueError("Insert/extend needs a positive length and a total of at most 600 seconds.")
        body.update(seconds=pos, until=pos, length=length)
    else:
        if not 0 <= start < end <= total or end-start < 0.08:
            raise ValueError("Select a section of at least 0.08 seconds within the song.")
        if op == "replace" and start < 0.08:
            raise ValueError("Replacement needs at least 0.08 seconds of preceding music.")
        if op == "remove" and total-(end-start) < 0.08:
            raise ValueError("Cannot remove the entire recording.")
        body.update(seconds=start, until=end)
        if op == "remove":
            body["length"] = 0
    if op not in ("remove", "rerender"):
        caption = str(edit.get("caption") or "").strip()
        if caption:
            body["caption"] = caption
        if edit.get("change_lyrics"):
            body["lyrics"] = str(edit.get("lyrics") or "")
        if op in ("replace", "insert") and int(edit.get("next_line", -1)) >= 0:
            body["next_line"] = int(edit["next_line"])
    if edit.get("filter_override"):
        strength = number(edit.get("hissyfilter", 0), "Hissyfilter")
        if not 0 <= strength <= 1:
            raise ValueError("Hissyfilter must be between 0 and 1.")
        body["hissyfilter"] = strength
    if len(str(body).encode("utf-8")) > 60000:
        raise ValueError("Edit text is too long.")
    return body


def cancellable_call(check, call, *args):
    """Wait for a long local API call without preventing queue cancellation.
    On cancellation the worker's existing cleanup stops the owned service.
    """
    result = Queue(maxsize=1)
    def run():
        try:
            result.put((True, call(*args)))
        except Exception as exc:
            result.put((False, exc))
    Thread(target=run, daemon=True).start()
    while True:
        check()
        try:
            ok, value = result.get(timeout=0.25)
        except Empty:
            continue
        if not ok:
            raise value
        check()
        return value


def start_edit(a, base, info, call, report, check, root, diagnostic=None):
    """Resolve source without mutating an existing song or touching its disk file."""
    edit = a["edit"]
    source = Path(root) / a["reference"]
    if source_stamp(source) != edit.get("stamp"):
        raise ValueError("Source changed after queueing. Reload the waveform and queue again.")
    duration = number(edit["duration"], "source length")
    body = edit_body(edit, a["options"]["seed"], duration)
    if body.get("hissyfilter", 0) > 0 and info.get("hissyfilter") is not True:
        raise RuntimeError("Hissyfilter is unavailable. Install Audio encoder & Hissyfilter in ACE Settings.")
    sid = a.get("source")
    native_continue = edit["operation"] == "extend" and edit.get("extend_mode") in ("auto", "target")
    measured_duration = duration
    original = {}
    if not sid:
        # Never change title/lyrics on an existing library recording.
        caption = str(edit.get("source_caption") or "").strip()
        if not caption:
            raise ValueError("Enter the original recording description before importing.")
        report("Importing source audio", 7)
        upload = call(base, "library/upload", source.read_bytes(), 180, source.name)
        sid = upload.get("id") or (upload.get("session") or {}).get("id") or (upload.get("song") or {}).get("id")
        if not sid:
            raise RuntimeError("ACE returned no source session ID.")
        check()
        route = "sessions/" + quote(str(sid), safe="")
        call(base, route + "/song", {"caption": caption, "lyrics": str(edit.get("source_lyrics") or "")}, 30)
        report("Encoding imported recording", 8)
        try:
            encoded = cancellable_call(check, call, base, route + "/encode", {}, 1800)
        except Exception as exc:
            check()
            raise RuntimeError("Audio encoding failed. Install the optional audio encoder and retry. " + str(exc)) from exc
        check()
        # /encode.seconds is the wall-clock encoding time, NOT song length.
        # The API reports encoded audio in 25 frames/sec. Keep the stamped,
        # measured waveform duration as a fallback if frames are unavailable.
        frames = encoded.get("frames")
        if frames is not None:
            if (isinstance(frames, bool) or not isinstance(frames, int)
                    or frames <= 0):
                raise RuntimeError("ACE returned an invalid encoded frame count.")
            encoded_duration = frames / 25.0
            if abs(encoded_duration - duration) > 0.25:
                raise RuntimeError(
                    f"Encoded audio length ({encoded_duration:.3f}s) differs from "
                    f"the source waveform ({duration:.3f}s). Reload the original audio and retry."
                )
            # Do not place a cut past the actual file end if the final codec
            # frame was padded. ACE will round the request to its token grid.
            duration = min(duration, encoded_duration)
        if diagnostic:
            diagnostic(f"Audio encoder: frames={frames}, elapsed={encoded.get('seconds')}s; "
                       f"source duration used={duration:.5f}s")
        body = edit_body(edit, a["options"]["seed"], duration)
        if native_continue:
            try:
                original = call(base, route, timeout=15)
            except Exception as exc:
                check()
                if diagnostic:
                    diagnostic("ACE imported session metadata unavailable: " + str(exc))
    else:
        route = "sessions/" + quote(str(sid), safe="")
        report("Checking original ACE session", 7)
        try:
            original = call(base, route, timeout=15)
        except Exception as exc:
            raise RuntimeError("Original ACE session not available. Select 'Import as audio' to use the optional encoder. " + str(exc)) from exc
        if original.get("status") != "complete":
            raise ValueError("Only completed songs can be edited. Import as audio if necessary.")
        if edit["operation"] == "extend" and edit.get("extend_mode") == "target" and (original.get("options") or {}).get("abc"):
            raise ValueError("Target duration requires an audio-only ACE session. Import as audio or choose Fixed extension.")
        # Actual source length, not requested song duration. Some releases
        # include it in the song object; otherwise use the final event.
        actual = (original.get("song") or {}).get("seconds")
        if not native_continue and (not isinstance(actual, (int, float)) or actual <= 0):
            seq = 0
            for _ in range(500):
                check()
                page = call(base, route + "/events?since=" + str(seq), timeout=30)
                events = page.get("events") or []
                for event in events:
                    if event.get("event") == "audio" and event.get("end"):
                        actual = event["end"] / 48000
                    elif event.get("event") == "status" and event.get("samples"):
                        actual = event["samples"] / 48000
                if len(events) < 256:
                    break
                new = events[-1]["seq"]
                if new <= seq:
                    break
                seq = new
        if not native_continue and isinstance(actual, (int, float)) and actual > 0:
            if abs(actual-duration) > 0.25:
                raise ValueError("Audio length differs from its ACE session. Use Import as audio.")
            duration = float(actual)
            body = edit_body(edit, a["options"]["seed"], duration)
    if native_continue:
        committed, reported = _committed_duration(base, route, call, check, original, diagnostic)
        actual = committed if committed is not None else reported
        if actual is not None:
            # Do not silently edit the wrong/stale session or drop a section.
            if abs(actual - measured_duration) > 0.640001:
                raise ValueError(f"ACE committed audio ({actual:.5f}s) differs from the "
                                 f"source ({measured_duration:.5f}s). Reload the original audio.")
            duration = min(duration, actual)
            body = edit_body(edit, a["options"]["seed"], duration)
        if diagnostic:
            diagnostic(f"Continue boundary: measured={measured_duration:.5f}s, "
                       f"committed={committed}, session_seconds={reported}, "
                       f"selected={duration:.5f}s")
    check()
    report("Starting " + edit["operation"], 9)
    if diagnostic:
        # Exact timing as sent after source encoding; omit lyric/caption text.
        target = (duration + body["length"]) if edit["operation"] in ("extend", "insert") and "length" in body else body.get("duration")
        diagnostic(f"Edit request: source={sid}, source_duration={duration:g}s, "
                   + (f"extension_mode={edit.get('extend_mode', 'fixed')}, " if edit["operation"] == "extend" else "")
                   + (f"target_duration={target:g}s, " if target is not None else "")
                   + repr({k: v for k, v in body.items() if k not in ("lyrics", "caption")}))
        diagnostic(f"Lyric input: imported_source_chars={len(str(edit.get('source_lyrics') or '')) if not a.get('source') else 'native'}, "
                   f"override_sent={'lyrics' in body}, override_chars={len(body.get('lyrics', '')) if 'lyrics' in body else 'inherited'}")
    if native_continue:
        song = _continue_request(base, route, call, check, body, measured_duration, diagnostic)
    else:
        try:
            song = call(base, route + "/retake", body, 120)
        except Exception as exc:
            check()
            if _bad_request(exc):
                raise RetakeRejected(str(exc)) from exc
            raise
    if not song.get("id") or song["id"] == sid:
        raise RuntimeError("ACE did not return a new editing session.")
    return song, sid
