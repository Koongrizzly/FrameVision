"""FrameVision Flash integration. No Qt imports in the queue worker."""

import os, json, time, subprocess, re, uuid, shutil, traceback
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "runtime/fv_ace_music"
BIN = RT / "acemusic.exe"
STATE = RT / "fv_live.json"
MARK = RT / "queue_resident.json"
MODEL = ROOT / "models/ace_music_v1_flash"
OUT = ROOT / "output/audio/ace_music"
WORKER = ROOT / "helpers/worker.py"
HOOK = """    if (job.get("args") or {}).get("fv_flash_v2"):
        try:
            from helpers.fv_flash_engine import queue_run
        except ModuleNotFoundError:
            from fv_flash_engine import queue_run
        return queue_run(job, globals())
"""


def installed():
    return WORKER.exists() and HOOK in WORKER.read_text(encoding="utf-8-sig")


def integrate():
    if installed():
        return
    data = WORKER.read_bytes()
    s = data.decode("utf-8-sig").replace("\r\n", "\n")
    key = "def ace_music_flash_generate(job, cfg, mani):\n"
    if s.count(key) != 1 or not all(
        "def " + i + "(" in s
        for i in (
            "_flash_stop_resident",
            "_flash_environment",
            "_cancel_requested",
            "_progress_set",
            "_mark_error",
            "_patch_running_json",
            "_note_cancel",
        )
    ):
        raise RuntimeError("Worker version not recognized. No changes made.")
    s = s.replace(key, key + HOOK)
    compile(s, str(WORKER), "exec")
    tmp = WORKER.with_suffix(".flash.tmp")
    tmp.write_bytes(
        s.replace("\n", "\r\n" if b"\r\n" in data else "\n").encode(
            "utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "utf-8"
        )
    )
    shutil.copy2(
        WORKER, WORKER.with_suffix(".py.flash-" + uuid.uuid4().hex[:8] + ".bak")
    )
    if WORKER.read_bytes() != data:
        raise RuntimeError("Worker changed during installation")
    tmp.replace(WORKER)


def write(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + "." + uuid.uuid4().hex + ".tmp")
    t.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf8")
    for _ in range(10):
        try:
            t.replace(p)
            return
        except PermissionError:
            time.sleep(0.025)
    t.replace(p)


def read(p):
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError):
        return {}


def path(v):
    return ROOT / Path(v)


def call(base, route, data=None, timeout=10, filename=None):
    if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", base):
        raise ValueError("Invalid local service")
    raw = isinstance(data, bytes)
    req = Request(
        base + "/api/" + route,
        (
            None
            if data is None
            else data if raw else json.dumps(data, ensure_ascii=False).encode()
        ),
        {"Content-Type": "application/octet-stream" if raw else "application/json"},
    )
    if filename:
        req.add_header("X-Filename", quote(filename, safe=""))
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=timeout) as f:
            b = f.read()
    except HTTPError as e:
        raise RuntimeError(str(e) + " " + e.read(1024).decode(errors="replace")) from e
    if route.split("?")[0].split("/")[-1] in ("pcm", "flac", "wav", "mp3"):
        return b
    return json.loads(b or b"{}")


def discover(env):
    r = subprocess.run(
        [str(BIN), "ps"],
        env=env,
        cwd=ROOT,
        capture_output=True,
        timeout=12,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    ports = re.findall(
        r"(?:127\.0\.0\.1|localhost):(\d+)", r.stdout.decode(errors="replace")
    )
    for port in dict.fromkeys(ports + ["23765"]):
        b = "http://127.0.0.1:" + port
        try:
            if call(b, "identity", timeout=1).get("service") == "acemusic":
                return b
        except Exception:
            pass
    raise RuntimeError("ACE service unavailable. Load models in Settings first.")


def config(c, env):
    flags = ["--models", str(path(c["models"])), "--out", str(ROOT / "data" / "ace-flash")]
    for key in ("target", "dit", "decoder", "drafter", "lora"):
        if c.get(key):
            p = path(c[key])
            if not p.exists():
                raise ValueError("Missing " + str(p))
            flags.extend(["--" + key, str(p)])
    if c.get("lora"):
        flags.extend(["--lora-scale", str(c["scale"])])
    if not c.get("target") and c.get("precision"):
        flags.extend(["--precision", c["precision"]])
    if c.get("depth"):
        flags.extend(["--loop-depth", str(c["depth"])])
    if c.get("staged"):
        flags.append("--staged")
    for key in ("decoder_half", "low_vram", "split_vocab"):
        if c.get(key):
            env["ACEMUSIC_" + key.upper()] = c[key]
    return flags


class Cancelled(Exception):
    pass


def run(a, env, progress, cancel, unload):
    RT.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    c = a["config"]
    opts = a["options"].copy()
    mode = a["action"]
    out = path(a["output"])
    out.mkdir(parents=True, exist_ok=True)
    log = ROOT / "logs/ace_music" / ("flash_" + token + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    state = dict(
        token=token,
        action=mode,
        status="Starting",
        options=opts,
        seconds=0,
        log=str(log),
    )
    state["options"] = {k: v for k, v in opts.items() if k != "score"}

    def update(msg, n=1, **kw):
        state.update(status=msg, **kw)
        write(STATE, state)
        progress(n, msg)

    def check():
        if cancel():
            raise Cancelled("Cancelled")

    batch = []
    base = ""
    route = ""
    done = False
    owned = False

    def cli(args, limit=3600):
        with log.open("ab") as f:
            proc = subprocess.Popen(
                [str(BIN), *args],
                cwd=ROOT,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            start = time.monotonic()
            try:
                while proc.poll() is None:
                    check()
                    if time.monotonic() - start > limit:
                        raise TimeoutError("ACE timed out")
                    time.sleep(0.25)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                raise RuntimeError("ACE command failed. " + str(log))

    try:
        check()
        update("Checking models")
        flags = config(c, env)
        if MARK.exists() and read(MARK).get("config") != c:
            unload()
        if not MARK.exists():
            try:
                existing = discover(env)
            except RuntimeError:
                existing = None
            if existing:
                raise RuntimeError(
                    "Another ACE service is running. Stop it before loading FrameVision models."
                )
        owned = True
        marker = dict(worker_pid=os.getpid(), ready=False, config=c)
        write(MARK, marker)
        update("Loading models / warming up", 3)
        cli(["service", "start", *flags])
        base = discover(env)
        info = call(base, "info")
        state.update(
            base=base,
            precision=info.get("flash_precision"),
            backend=info.get("lm_backend"),
        )
        if info.get("busy") or info.get("queued"):
            raise RuntimeError("ACE is busy")
        check()
        if mode == "load":
            update("Models ready", 100, finished=True)
            done = True
            return []
        if mode == "benchmark":
            update("Running ACE benchmark", 8)
            cli(
                ["profile", "--yes", "-o", str(out / ("profile_" + token + ".md"))],
                7200,
            )
            p = out / ("profile_" + token + ".md")
            if not p.is_file():
                raise RuntimeError("ACE returned no profile report")
            update("Benchmark saved", 100, file=str(p), finished=True)
            done = True
            return [str(p)]
        if mode == "cover":
            src = path(a["reference"])
            if src.suffix.lower() == ".abc":
                opts.update(score=src.read_text(encoding="utf-8-sig"), abc=True)
            else:
                update("Reading reference score", 7)
                sid = a.get("source")
                if not sid:
                    if src.suffix.lower() == ".json":
                        raise ValueError("This JSON has no saved ACE session.")
                    if src.stat().st_size > 300 * 1024**2:
                        raise ValueError("Reference exceeds 300 MB")
                    upload = call(
                        base, "library/upload", src.read_bytes(), 180, src.name
                    )
                    sid = (
                        upload.get("id")
                        or upload.get("session", {}).get("id")
                        or upload["song"]["id"]
                    )
                score = call(
                    base, "sessions/" + quote(sid, safe="") + "/score", {}, 1200
                )
                opts.update(score=score["abc"], abc=True, duration=score["seconds"])
                opts.pop("max_duration", None)
        check()
        if mode == "retake":
            song = call(
                base,
                "sessions/" + quote(a["source"], safe="") + "/retake",
                {"seconds": a["cut"], "seed": opts["seed"]},
                60,
            )
        elif mode == "resume":
            song = call(
                base, "sessions/" + quote(a["source"], safe="") + "/resume", {}, 60
            )
        else:
            if mode == "plan":
                opts.update(abc=False, music=False)
                opts.pop("score", None)
            if mode == "score":
                opts.update(abc=True, music=False)
            if len(json.dumps(opts, ensure_ascii=False).encode()) > 65536:
                raise ValueError("Flash input exceeds 64 KiB")
            song = call(base, "sessions", opts, 60)
        batch = song.get("batch") or [song["id"]]
        results = []
        for current in batch:
            if current != song["id"]:
                song = call(base, "sessions/" + quote(current, safe=""))
            sid = current
            route = "sessions/" + quote(sid, safe="")
            resolved = song.get("options") or opts
            state.update(
                token=token + sid,
                frames=0,
                seconds=0,
                id=sid,
                seed=resolved.get("seed"),
                target=resolved.get("duration"),
                started=time.time(),
            )
            state.pop("file", None)
            state.pop("abc_file", None)
            seq = frames = 0
            stage = "Planning"
            abc = ""
            meta = {}
            timings = {}
            err = ""
            last = 0
            while True:
                check()
                page = call(
                    base,
                    route + "/events?since=" + str(seq) + "&progress=1",
                    timeout=30,
                )
                status = page["status"]
                for e in page["events"]:
                    seq = e["seq"]
                    kind = e["event"]
                    if kind == "metadata":
                        meta = e["metadata"]
                        state.update(
                            plan=meta,
                            target=meta.get("duration") or state.get("target"),
                        )
                    elif kind in ("abc", "abc_final"):
                        abc = e["text"]
                        stage = "Writing score"
                    elif kind == "lm_progress":
                        stage = {
                            "abc": "Writing score",
                            "music": "Writing music",
                            "plan": "Planning",
                        }.get(e.get("stage"), "Generating")
                    elif kind == "stage_end":
                        timings[e["stage"]] = e.get("seconds")
                    elif kind in ("dit", "decoder"):
                        timings[kind] = (timings.get(kind) or 0) + e.get("seconds", 0)
                    elif kind == "audio":
                        frames = e["end"]
                        state.update(frames=frames, seconds=frames / 48000)
                        stage = "Rendering"
                    elif kind == "error":
                        err = e.get("message", "")
                if len(page["events"]) >= 256:
                    continue
                if status == "failed":
                    raise RuntimeError(err or "Song failed")
                if status in ("complete", "stopped"):
                    break
                if time.monotonic() - last > 0.65:
                    last = time.monotonic()
                    target = float(state.get("target") or 0)
                    sec = frames / 48000
                    msg = stage if status == "running" else status.title()
                    if sec:
                        msg += f" · {sec:.1f}s" + (f" / {target:g}s" if target else "")
                    update(
                        msg,
                        min(95, 10 + int(85 * sec / max(target, sec, 1))),
                        phase=status,
                        timings=timings,
                    )
                time.sleep(0.3)
            check()
            prefix = out / (
                "ace_"
                + time.strftime("%Y%m%d_%H%M%S")
                + "_"
                + str(int(resolved.get("seed") or 0))
                + "_"
                + token[:8]
            )
            files = []
            if frames:
                fmt = a["audio_format"]
                if fmt not in ("flac", "wav", "mp3"):
                    raise ValueError("Unknown format")
                p = prefix.with_suffix("." + fmt)
                data = call(base, route + "/" + fmt, timeout=180)
                if not data:
                    raise RuntimeError("Empty export")
                p.write_bytes(data)
                files.append(str(p))
                state["file"] = str(p)
            if abc:
                p = prefix.with_suffix(".abc")
                p.write_text(abc, encoding="utf8")
                files.append(str(p))
                state["abc_file"] = str(p)
            if not files and not (mode == "plan" and meta):
                raise RuntimeError("No audio or score received")
            details = dict(
                session=sid,
                options=dict(opts, seed=resolved.get("seed", opts["seed"])),
                resolved=resolved,
                plan=meta,
                timings=timings,
                engine=c,
                status=status,
                files=files,
                source=a.get("source"),
                cut=a.get("cut"),
            )
            j = prefix.with_suffix(".json")
            write(j, details)
            if mode == "plan":
                write(RT / "last_plan.json", dict(plan=meta, seed=opts["seed"]))
            if frames:
                write(
                    RT / "last_song.json",
                    dict(file=state["file"], abc_file=state.get("abc_file")),
                )
            results.extend(files or [str(j)])
        update(
            "Partial song saved" if status == "stopped" else "Complete",
            100,
            finished=True,
            phase=status,
            sidecar=str(j),
            timings=timings,
        )
        done = True
        return results
    except Exception as exc:
        for current in batch:
            try:
                call(base, "sessions/" + quote(current, safe="") + "/stop", {})
            except Exception:
                pass
        with log.open("a", encoding="utf8") as f:
            traceback.print_exc(file=f)
        update(str(exc), 1, finished=True, error=True)
        raise
    finally:
        if owned:
            if done and (a["keep_warm"] or mode == "load") and not cancel():
                write(MARK, dict(marker, ready=True))
            else:
                unload()


def queue_run(job, g):
    try:
        files = run(
            job["args"],
            g["_flash_environment"](),
            g["_progress_set"],
            g["_cancel_requested"],
            g["_flash_stop_resident"],
        )
        if files:
            job.update(files=files, produced=files[0])
            g["_patch_running_json"]({"files": files, "produced": files[0]})
        return 0
    except Cancelled:
        g["_note_cancel"]("Cancelled by user")
        return 130
    except Exception as e:
        g["_mark_error"](job, str(e))
        g["_patch_running_json"]({"error": str(e)})
        return 2
