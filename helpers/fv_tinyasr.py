"""FrameVision TinyASR CPU backend (native C API v10, isolated inference).
Only the selected language pack is downloaded; everything persistent is local
to models/asr/tinyasr. No Python packages or system PATH changes are required.
"""
from __future__ import annotations

import ctypes as C
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from array import array

HF_REV = "444b8ff30da9237f4b0e9532bf483d158dde40cb"
HF = f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{HF_REV}/models/"
GH = "https://api.github.com/repos/dkaraush/tinyasr"
HOST = "x86_64-pc-windows-gnu"
# The language code and the actual pack are separate; no assumption that
# the first language in a multilingual pack is English.
PACK_GROUPS = (
    ("en-ru-uk", "en:English,ru:Russian,uk:Ukrainian"),
    ("nl-sv-no-da-is-af", "nl:Dutch,sv:Swedish,no:Norwegian,da:Danish,is:Icelandic,af:Afrikaans"),
    ("fr-de", "fr:French,de:German"),
    ("en-es-it-pt", "es:Spanish,it:Italian,pt:Portuguese"),
    ("ar", "ar:Arabic"), ("am", "am:Amharic"), ("be", "be:Belarusian"),
    ("bg-sr-hr-bs-sl-mk", "bg:Bulgarian,sr:Serbian,hr:Croatian,bs:Bosnian,sl:Slovenian,mk:Macedonian"),
    ("bn", "bn:Bengali"), ("el", "el:Greek"), ("fa", "fa:Persian"),
    ("en-km", "km:Khmer"), ("gu-bn-pa-si-or-as", "gu:Gujarati,pa:Punjabi,si:Sinhala,or:Odia,as:Assamese"),
    ("he", "he:Hebrew"), ("hi-mr-ur", "hi:Hindi,mr:Marathi,ur:Urdu"),
    ("hu-fi-et", "hu:Hungarian,fi:Finnish,et:Estonian"),
    ("id-ms", "id:Indonesian,ms:Malay"), ("ja", "ja:Japanese"),
    ("ka-hy", "ka:Georgian,hy:Armenian"), ("kk-ky", "kk:Kazakh,ky:Kyrgyz"),
    ("ko", "ko:Korean"), ("ku", "ku:Kurdish"), ("lt-lv", "lt:Lithuanian,lv:Latvian"),
    ("mn", "mn:Mongolian"), ("my", "my:Burmese"), ("pl-cs-sk", "pl:Polish,cs:Czech,sk:Slovak"),
    ("ro-sq", "ro:Romanian,sq:Albanian"), ("ta-te-kn-ml", "ta:Tamil,te:Telugu,kn:Kannada,ml:Malayalam"),
    ("tg", "tg:Tajik"), ("th-lo", "th:Thai,lo:Lao"), ("tk", "tk:Turkmen"),
    ("tr-az", "tr:Turkish,az:Azerbaijani"), ("tt-ba", "tt:Tatar,ba:Bashkir"),
    ("uz", "uz:Uzbek"), ("vi", "vi:Vietnamese"), ("yue", "yue:Cantonese"), ("zh", "zh:Chinese"),
)
LANGUAGES = {}
for pack, entries in PACK_GROUPS:
    for entry in entries.split(","):
        code, name = entry.split(":", 1)
        LANGUAGES[code] = (name, pack)
LANGUAGE_CHOICES = sorted(((name, code) for code, (name, _) in LANGUAGES.items()))


def model_dir(root):
    return Path(root) / "models" / "asr" / "tinyasr"


def dll_path(root):
    return model_dir(root) / ("tinyasr.dll" if os.name == "nt" else "libtinyasr.so")


def runtime_ready(root):
    return dll_path(root).is_file()


def _open(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "FrameVision-TinyASR/1.0"}), timeout=90)


def _download(url, path, status, label):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        with _open(url) as response, part.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done, last = 0, 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if done - last >= 4 * 1024 * 1024:
                    last = done
                    status(f"{label}: {done / 1048576:.0f} MB" + (f" / {total / 1048576:.0f} MB" if total else ""))
            if not done or (total and done != total):
                raise RuntimeError("Incomplete download: " + path.name)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _pack(folder, name, status):
    dst = folder / name
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst
    compressed = folder / (name + ".gz")
    if not compressed.is_file():
        _download(HF + compressed.name, compressed, status, "Downloading TinyASR " + name)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with gzip.open(compressed, "rb") as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out)
        if tmp.stat().st_size < 1024:
            raise RuntimeError("Incomplete TinyASR model")
        os.replace(tmp, dst)
        compressed.unlink(missing_ok=True)
    except Exception:
        compressed.unlink(missing_ok=True)
        raise
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def _run(args, env=None, cwd=None, timeout=900):
    p = subprocess.run([str(x) for x in args], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        msg = (p.stderr or p.stdout).decode("utf-8", "replace")
        raise RuntimeError(f"{Path(args[0]).name} exited with {p.returncode}: {msg[-1500:]}")
    return p.stdout


def _json_url(url):
    with _open(url) as r:
        return json.load(r)


def install_runtime(root, status):
    """Build the upstream DLL once. Keep the optional Rust toolchain portable."""
    dll = dll_path(root)
    if dll.is_file():
        return dll
    if os.name != "nt":
        raise RuntimeError("Place a compiled C API v10 libtinyasr.so in " + str(dll.parent))
    folder = dll.parent
    folder.mkdir(parents=True, exist_ok=True)
    tools = folder / "build_tools"
    tools.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["RUSTUP_HOME"] = str(tools / "rustup")
    env["CARGO_HOME"] = str(tools / "cargo")
    env["PATH"] = str(tools / "cargo" / "bin") + os.pathsep + env.get("PATH", "")
    cargo = tools / "cargo" / "bin" / "cargo.exe"
    if not cargo.is_file():
        status("Installing portable Rust build tools (one time)…")
        bootstrap = tools / "rustup-init.exe"
        if not bootstrap.is_file():
            _download(f"https://static.rust-lang.org/rustup/dist/{HOST}/rustup-init.exe",
                      bootstrap, status, "Downloading Rust installer")
        _run([bootstrap, "-y", "--no-modify-path", "--profile", "minimal",
              "--default-host", HOST, "--default-toolchain", "stable"], env=env, timeout=1800)
    # Fetch only source, not the ~1.4 GB model collection from GitHub.
    status("Downloading TinyASR native source…")
    # Resolve a single commit before fetching its tree/files.
    commit = _json_url(GH + "/commits/main")["sha"]
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise RuntimeError("Invalid TinyASR source revision")
    tree = _json_url(GH + "/git/trees/" + commit + "?recursive=1")
    if tree.get("truncated") or not isinstance(tree.get("tree"), list):
        raise RuntimeError("Incomplete TinyASR source listing")
    source = folder / "source" / commit
    base = f"https://raw.githubusercontent.com/dkaraush/tinyasr/{commit}/"
    for item in tree.get("tree", []):
        name = item.get("path", "")
        if item.get("type") != "blob" or not (name.startswith(("src/", "include/")) or name in ("Cargo.toml", "README.md", "LICENSE", "LICENSE-EXCEPTION.md", "Cargo.lock")):
            continue
        if ".." in Path(name).parts or "\\" in name:
            raise RuntimeError("Invalid upstream source path")
        target = source / name
        if not target.is_file():
            _download(base + name, target, status, "Downloading TinyASR source")
    manifest = source / "Cargo.toml"
    original = manifest.read_text(encoding="utf-8")
    # Upstream ships rlib/staticlib, not a DLL. Use its exported C ABI.
    replacement, n = re.subn(r'(?m)^crate-type\s*=\s*\[[^\n]*\]', 'crate-type = ["cdylib"]', original, count=1)
    if not n:
        raise RuntimeError("TinyASR source layout has changed; cannot build DLL")
    manifest.write_text(replacement, encoding="utf-8")
    status("Compiling TinyASR CPU runtime…")
    try:
        _run([cargo, "build", "--release", "--features", "c-api", "--target", HOST],
             env=env, cwd=source, timeout=1800)
    finally:
        manifest.write_text(original, encoding="utf-8")
    binary = source / "target" / HOST / "release" / "tinyasr.dll"
    if not binary.is_file():
        raise RuntimeError("Native build did not produce tinyasr.dll")
    # ABI test in a child so a broken build cannot crash FrameVision.
    _run([sys.executable, __file__, "--check", binary], timeout=30)
    tmp = dll.with_suffix(".dll.part")
    shutil.copyfile(binary, tmp)
    os.replace(tmp, dll)
    (folder / "runtime_revision.txt").write_text(commit, encoding="ascii")
    return dll


def _ffmpeg(root):
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    for sub in ("presets/bin", "presets/bin/ffmpeg/bin", "presets/bin/ffmpeg"):
        p = Path(root) / sub / exe
        if p.is_file():
            return p
    p = shutil.which(exe)
    if p:
        return p
    raise RuntimeError("Missing bundled FFmpeg (presets/bin)")


def _api(path):
    d = C.CDLL(str(path))
    def sig(name, result, *args):
        f = getattr(d, "tinyasr_" + name)
        f.restype, f.argtypes = result, list(args)
        return f
    P, Z, I, S, F = C.c_void_p, C.c_size_t, C.c_uint32, C.c_char_p, C.POINTER(C.c_float)
    if sig("version", I)() != 10:
        raise RuntimeError("TinyASR requires C API version 10; this DLL is incompatible")
    return {
        "load": sig("load_file", P, S, S, P, Z), "free": sig("free", None, P),
        "threads": sig("set_threads", None, P, I), "count": sig("lang_count", I, P),
        "lang": sig("lang", S, P, I), "new": sig("file_new", P, P, S, I, P, Z),
        "push": sig("file_push", None, P, F, Z), "next": sig("file_next", S, P),
        "finish": sig("file_finish", None, P), "file_free": sig("file_free", None, P),
    }


def _infer(dll, asr, vad, wav, code):
    api = _api(dll)
    err = C.create_string_buffer(1024)
    model = api["load"](os.fsencode(asr), os.fsencode(vad), err, len(err))
    if not model:
        raise RuntimeError(err.value.decode("utf-8", "replace"))
    session = None
    words = []
    try:
        api["threads"](model, min(4, os.cpu_count() or 1))
        codes = [api["lang"](model, x).decode("utf-8") for x in range(api["count"](model))]
        lang = next((x for x in codes if x.lower() == code.lower()), None)
        if not lang:
            lang = next((x for x in codes if x.lower().split("-")[0] == code.lower()), None)
        if not lang:
            raise RuntimeError(f"Selected language {code} not in this pack: {', '.join(codes)}")
        session = api["new"](model, lang.encode("utf-8"), 4, err, len(err))
        if not session:
            raise RuntimeError(err.value.decode("utf-8", "replace"))
        def drain():
            while True:
                raw = api["next"](session)
                if not raw:
                    break
                data = json.loads(raw)
                if not isinstance(data, list):
                    raise RuntimeError("Unexpected TinyASR transcript format")
                words.extend(data)
        with wave.open(str(wav), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
                raise RuntimeError("Expected 16 kHz mono PCM WAV")
            while True:
                buf = f.readframes(16000)
                if not buf:
                    break
                pcm = array("h")
                pcm.frombytes(buf)
                if sys.byteorder != "little":
                    pcm.byteswap()
                floats = (C.c_float * len(pcm))(*(x / 32768.0 for x in pcm))
                api["push"](session, floats, len(pcm))
                drain()
        api["finish"](session)
        drain()
        text = ""
        for word in words:
            value = str(word.get("text", ""))
            if not value:
                continue
            if text and not word.get("join") and not text.endswith(("\n", " ")) and not value.startswith(("\n", " ")):
                text += " "
            text += value
        return text.strip()
    finally:
        if session:
            api["file_free"](session)
        api["free"](model)


def recognize(root, path, language, status, allow_install=False):
    if language not in LANGUAGES:
        raise RuntimeError("Choose a supported TinyASR language in Chat Settings")
    folder = model_dir(root)
    if not runtime_ready(root) and not allow_install:
        raise RuntimeError("Install TinyASR first from desktop Chat Settings / microphone")
    dll = install_runtime(root, status)
    asr = _pack(folder, LANGUAGES[language][1] + ".tzf", status)
    vad = _pack(folder, "silero_vad.onnx", status)
    status("Transcribing with TinyASR (CPU)…")
    start = time.perf_counter()
    temp = Path(root) / "temp"
    temp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tinyasr_", dir=temp) as td:
        wav = Path(td) / "input.wav"
        env = os.environ.copy()
        env.pop("FFREPORT", None)
        _run([_ffmpeg(root), "-nostdin", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1",
              "-ar", "16000", "-c:a", "pcm_s16le", wav], env=env)
        raw = _run([sys.executable, __file__, "--infer", dll, asr, vad, wav, language])
        result = json.loads(raw.decode("utf-8"))
    text = str(result.get("text", "")).strip()
    if not text:
        raise RuntimeError("No speech detected")
    return text, time.perf_counter() - start


# Qt is imported only by FrameVision; inference is a separate, stdlib-only child.
if __name__ != "__main__":
    from PySide6 import QtCore

    class TinyRecognitionThread(QtCore.QThread):
        status = QtCore.Signal(str)
        result = QtCore.Signal(str, float)
        failed = QtCore.Signal(str)

        def __init__(self, root, path, language, allow_install, parent=None):
            super().__init__(parent)
            self.root, self.path, self.language = root, Path(path), language
            self.allow_install = allow_install

        def run(self):
            try:
                text, elapsed = recognize(self.root, self.path, self.language, self.status.emit, self.allow_install)
                self.result.emit(text, elapsed)
            except Exception as exc:
                try:
                    folder = model_dir(self.root)
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "last_error.txt").write_text(str(exc), encoding="utf-8")
                except OSError:
                    pass
                self.failed.emit(str(exc))

else:
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "--check":
            _api(sys.argv[2])
        elif len(sys.argv) == 7 and sys.argv[1] == "--infer":
            text = _infer(*sys.argv[2:])
            sys.stdout.buffer.write(json.dumps({"text": text}, ensure_ascii=False).encode("utf-8"))
        else:
            raise RuntimeError("Invalid TinyASR worker command")
    except Exception as exc:
        sys.stderr.write(str(exc))
        sys.exit(1)
