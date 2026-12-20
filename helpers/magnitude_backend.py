"""FrameVision-owned Magnitude CLI lifecycle and local model inventory.

No browser, no model downloads, no additional Python dependencies.
Only models advertised by the inference API and mapped to an existing GGUF
in the user's chat folder are eligible. Unknown/ambiguous mappings fail closed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.request
import urllib.parse
from pathlib import Path

PORT = 10100
BASE = f"http://127.0.0.1:{PORT}/inference"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CONFIG = Path.home() / ".magnitude" / "config.json"
INSTALL = (
    "$ErrorActionPreference='Stop'; "
    "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; "
    "& ([scriptblock]::Create((Invoke-RestMethod 'https://magnitude.dev/install.ps1')))"
)

def find_cli():
    options = []
    if os.name == "nt":
        options.append(Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs" / "Magnitude CLI" / "magnitude.exe")
        current = Path.home() / ".magnitude" / "cli" / "current"
        try:
            v = current.read_text().strip()
            if v and Path(v).name == v and v not in (".", ".."):
                options.append(current.parent / v / "magnitude.exe")
        except OSError:
            pass
    found = shutil.which("magnitude")
    if found:
        options.append(Path(found))
    return next((str(x) for x in options if x.is_file()), "")

def port_open():
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=0.3):
            return True
    except OSError:
        return False

def api_models():
    with urllib.request.urlopen(BASE + "/v1/models", timeout=4) as response:
        payload = json.load(response)
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise RuntimeError("Unexpected Magnitude models response")
    return [x for x in payload["data"] if isinstance(x, dict) and isinstance(x.get("id"), str)]

def canonical(path):
    # All shards are part of the same model; never conflate different quants.
    path = os.path.normcase(os.path.realpath(os.fspath(path)))
    return re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", path, flags=re.I)

def stem_key(path):
    basename = re.split(r"[/\\]", str(path))[-1]
    basename = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", basename, flags=re.I)
    basename = re.sub(r"\.gguf$", "", basename, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", basename.lower())

def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)

def records(value, ids):
    if isinstance(value, dict):
        found = [value.get(k) for k in ("id", "modelId", "model_id")]
        found = [x for x in found if isinstance(x, str) and x in ids]
        for ident in set(found):
            yield ident, value
        for key, sub in value.items():
            if key in ids and isinstance(sub, dict):
                yield key, sub
            yield from records(sub, ids)
    elif isinstance(value, list):
        for sub in value:
            yield from records(sub, ids)

def package_size(group):
    """Exact on-disk length of a whole GGUF, or every shard in a complete set."""
    if not group:
        return None
    shard_re = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.I)
    shards = [shard_re.search(str(p)) for p in group]
    if any(shards):
        if not all(shards):
            return None
        total = int(shards[0].group(2))
        if total < 1 or len(shards) != total or any(int(m.group(2)) != total for m in shards):
            return None
        if {int(m.group(1)) for m in shards} != set(range(1, total + 1)):
            return None
    elif len(group) != 1:
        return None
    try:
        return sum(os.path.getsize(p) for p in group)
    except OSError:
        return None


def is_projector(path):
    return bool(re.search(r"mm[-_]?proj|multimodal[-_ ]?projector", os.path.basename(path), re.I))


def projector_sizes(group):
    """Only explicit GGUF projector companions in this model's own folder.

    Magnitude can count a projector in storageBytes even though the chat model
    picker intentionally omits it. Never add arbitrary GGUFs or a drafter.
    Match a single actual companion by exact bytes, not a size tolerance.
    """
    if not group:
        return {}
    parent = os.path.dirname(group[0])
    result = {}
    for folder in (parent, os.path.join(parent, "mmproj"), os.path.join(parent, "vision")):
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if (entry.name.lower().endswith(".gguf") and is_projector(entry.name)
                            and entry.is_file() and folder_contains(parent, entry.path)):
                        result[entry.path] = os.path.getsize(entry.path)
        except OSError:
            continue
    return result


def folder_contains(folder, path):
    try:
        folder = os.path.normcase(os.path.realpath(folder))
        path = os.path.normcase(os.path.realpath(path))
        return os.path.commonpath([folder, path]) == folder
    except (OSError, ValueError, TypeError):
        return False


def inventory_package_sizes(paths):
    groups = {}
    for p in dict.fromkeys(paths):
        groups.setdefault(canonical(p), []).append(p)
    return {key: package_size(group) for key, group in groups.items()}


def inventory_projector_sizes(paths):
    groups = {}
    for p in dict.fromkeys(paths):
        if not is_projector(p):
            groups.setdefault(canonical(p), []).append(p)
    return {key: found for key, group in groups.items()
            if (found := projector_sizes(group))}


def match_models(paths, api, inventory, details=None):
    """Use exact path evidence, or Magnitude's actual folder + exact package
    byte count (0.3.44). Require a unique match in both directions. Never
    match on rounded GB, a partial shard, or a drafter/other quant filename."""
    ids = {x["id"] for x in api}
    evidence = {i: [] for i in ids}
    for ident, rec in records([api, inventory], ids):
        evidence[ident].append(rec)
    for ident, rec in (details or {}).items():
        if ident in ids:
            evidence[ident].append(rec)
    groups = {}
    for p in dict.fromkeys(paths):
        groups.setdefault(canonical(p), []).append(p)
    groups = {key: group for key, group in groups.items() if not is_projector(group[0])}
    sizes = {key: package_size(group) for key, group in groups.items()}
    projectors = {key: projector_sizes(group) for key, group in groups.items()}
    explicit_reject = set()
    if isinstance(inventory, dict):
        for rec in inventory.get("unsupported", []) + inventory.get("hidden", []):
            if isinstance(rec, dict) and isinstance(rec.get("path"), str) and os.path.isabs(rec["path"]):
                explicit_reject.add(canonical(rec["path"]))
    by_name = {}
    for key, group in groups.items():
        by_name.setdefault(stem_key(group[0]), set()).add(key)
    matches = {key: set() for key in groups}
    for ident, recs in evidence.items():
        exact, names, size_matches, companion_matches = set(), set(), set(), set()
        has_absolute = False
        has_folder_record = False
        for rec in recs:
            origin = rec.get("origin", {}) if isinstance(rec, dict) else {}
            source = origin.get("source", {}) if isinstance(origin, dict) else {}
            if isinstance(source, dict) and source.get("_tag") == "Folder" and isinstance(source.get("path"), str):
                has_folder_record = True
                root = source["path"]
                size = rec.get("storageBytes")
                # Native 0.3.44 inventory exposes a root folder, not the file.
                # Match only packages under that root, by full byte count.
                if os.path.isabs(root) and isinstance(size, int) and not isinstance(size, bool) and size > 0:
                    state = rec.get("servingState", {})
                    capabilities = state.get("capabilities", {}) if isinstance(state, dict) else {}
                    vision = isinstance(capabilities, dict) and capabilities.get("vision") is True
                    for key, group in groups.items():
                        n = sizes[key]
                        if n is None or not all(folder_contains(root, p) for p in group):
                            continue
                        if n == size:
                            size_matches.add(key)
                        elif vision and size > n:
                            hits = [p for p, count in projectors[key].items()
                                    if count == size - n and folder_contains(root, p)]
                            if len(hits) == 1:
                                companion_matches.add(key)
                # A curated variant or recommended drafter is *not* this
                # model's filename. Inspect only explicit own-file fields.
                values = strings({k: rec[k] for k in ("path", "file", "files", "filePath", "localPath", "paths", "filePaths") if k in rec})
            else:
                values = strings(rec)
            for value in values:
                if value.lower().startswith("file:"):
                    value = urllib.request.url2pathname(urllib.parse.urlparse(value).path)
                if not value.lower().endswith(".gguf"):
                    continue
                if os.path.isabs(value):
                    has_absolute = True
                    key = canonical(value)
                    if key in groups:
                        exact.add(key)
                elif not re.search(r"[/\\]", value):
                    names |= by_name.get(stem_key(value), set())
        if has_absolute:
            candidate = exact
        elif has_folder_record:
            candidate = size_matches | companion_matches
        else:
            candidate = names
        if len(candidate) == 1:
            key = next(iter(candidate))
            if key not in explicit_reject and sizes[key] is not None:
                matches[key].add(ident)
    return {p: next(iter(matches[key])) for key, group in groups.items()
            if len(matches[key]) == 1 for p in group}

def kill_owned(proc):
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=NO_WINDOW, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)

class Runtime:
    def __init__(self, root, status, lock=None, unlock=None):
        self.root = Path(root)
        self.status = status
        self.lock = lock or (lambda *args: None)
        self.unlock = unlock or (lambda: None)
        self.cancelled = threading.Event()
        self.server = None
        self.command = None
        self.cli = ""
        self.log_dir = self.root / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / ("magnitude_chat_" + time.strftime("%Y%m%d_%H%M%S") + ".log")
        self.env = dict(os.environ, MAGNITUDE_PORT=str(PORT), NO_COLOR="1")
        self._owns_lock = False

    def log(self, msg):
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(str(msg).rstrip() + "\n")

    def check(self):
        if self.cancelled.is_set():
            raise InterruptedError("Magnitude setup stopped")

    def run(self, args, timeout=90, allow_error=False):
        self.check()
        self.log("RUN: " + subprocess.list2cmdline(args))
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                cwd=str(self.root), env=self.env, creationflags=NO_WINDOW,
                                start_new_session=os.name != "nt")
        self.command = proc
        deadline = time.monotonic() + timeout
        try:
            while True:
                self.check()
                try:
                    out, err = proc.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Magnitude command timed out: " + " ".join(args[1:]))
            output = out.decode("utf-8", "replace")
            error = err.decode("utf-8", "replace")
            self.log(output + "\n" + error)
            if proc.returncode and not allow_error:
                raise RuntimeError((error or output or "Magnitude command failed").strip()[-1500:])
            return proc.returncode, output
        finally:
            kill_owned(proc)
            self.command = None

    def cli_json(self, args, timeout=90):
        _, out = self.run([self.cli, *args, "--json"], timeout=timeout)
        return json.loads(out.lstrip("\ufeff"))

    def prepare_config(self):
        if not CONFIG.exists():
            CONFIG.parent.mkdir(parents=True, exist_ok=True)
            store = self.root / "models" / "magnitude"
            store.mkdir(parents=True, exist_ok=True)
            data = {"autoDownloadUpdates": False, "network": {"enabled": False}}
            existing = CONFIG.parent / "models"
            if not existing.exists() or not any(existing.iterdir()):
                data["modelsDirectory"] = str(store)
            try:
                with CONFIG.open("x", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            except FileExistsError:
                pass

    def ensure_installed(self, install_allowed):
        self.cli = find_cli()
        if not self.cli:
            if not install_allowed:
                raise RuntimeError("Magnitude is not installed. Enable it in Chat Settings to approve installation.")
            if os.name != "nt":
                raise RuntimeError("Automatic Magnitude installation is Windows-only.")
            if port_open():
                raise RuntimeError("A service is already listening on the Magnitude port.")
            self.prepare_config()
            self.status("Installing Magnitude CLI…")
            self.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", INSTALL], timeout=900)
            self.cli = find_cli()
        if not self.cli:
            raise RuntimeError("Magnitude installer finished but its CLI executable was not found.")
        self.run([self.cli, "--version"], timeout=30)

    def start(self, model, scan_only):
        self.check()
        if port_open():
            if scan_only:
                api_models()  # only scan an already-running compatible local service
                return
            raise RuntimeError("Magnitude is already running outside FrameVision. Stop the standalone tester/server once, then retry. FrameVision needs to own the server to release VRAM for Queue jobs.")
        self.prepare_config()
        config = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
        if config.get("network", {}).get("enabled"):
            raise RuntimeError("Magnitude has network access enabled in its own settings. Disable it before letting FrameVision start the local server.")
        self.status("Starting Magnitude (first run may take a while)…")
        with self.log_path.open("ab") as out:
            self.server = subprocess.Popen([self.cli, "serve"], cwd=str(self.root),
                                           stdout=out, stderr=subprocess.STDOUT,
                                           env=self.env, creationflags=NO_WINDOW,
                                           start_new_session=os.name != "nt")
        self.lock(self.server.pid, model, self.cli)
        self._owns_lock = True
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            self.check()
            if self.server.poll() is not None:
                raise RuntimeError("Magnitude server exited; see " + str(self.log_path))
            try:
                api_models()
                return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError("Magnitude server startup timed out.")

    def scan(self, roots, paths):
        self.status("Registering the existing LLM folder…")
        for folder in roots:
            self.check()
            if not os.path.isdir(folder):
                continue
            code, out = self.run([self.cli, "models", "folders", "add", folder], timeout=120, allow_error=True)
            if code:
                # The CLI may report that a location was already registered.
                # Verify its presence; never silently ignore a real add failure.
                try:
                    registered = self.cli_json(["models", "folders", "list"])
                    if not any(os.path.isabs(x) and canonical(x) == canonical(folder) for x in strings(registered)):
                        raise RuntimeError("Registration failed for " + folder)
                except Exception as exc:
                    raise RuntimeError("Could not register " + folder + "; see " + str(self.log_path)) from exc
        self.status("Checking GGUF compatibility…")
        self.log("Local GGUF package sizes: " + json.dumps(inventory_package_sizes(paths), ensure_ascii=False))
        self.log("Local GGUF projector companions: " + json.dumps(inventory_projector_sizes(paths), ensure_ascii=False))
        deadline = time.monotonic() + 75
        last = None
        stable = 0
        scan_started = time.monotonic()
        api = []
        inventory = []
        while time.monotonic() < deadline:
            self.check()
            api = api_models()
            try:
                inventory = self.cli_json(["models", "list"], timeout=45)
            except (ValueError, RuntimeError) as exc:
                self.log("Inventory JSON unavailable: " + str(exc))
                inventory = []
            key = tuple(sorted(x["id"] for x in api))
            provisional = match_models(paths, api, inventory)
            stable = stable + 1 if key == last else 0
            last = key
            preparation = inventory.get("preparation", {}) if isinstance(inventory, dict) else {}
            assessed = (preparation.get("discovery", {}).get("complete") is True
                        and preparation.get("assessment", {}).get("complete") is True)
            advertised = {m.get("modelId") for m in inventory.get("models", []) if isinstance(m, dict)} if isinstance(inventory, dict) else set()
            if assessed and advertised <= set(key):
                break
            if key and (len(provisional) == len(paths) or
                        (stable >= 3 and time.monotonic() - scan_started >= 10)):
                break
            if not key and stable >= 5:
                # Discovery/assessment is asynchronous; leave extra time on an empty list.
                time.sleep(3)
            else:
                time.sleep(1.5)
        self.log("Inference API models: " + json.dumps(api, ensure_ascii=False))
        mapping = match_models(paths, api, inventory)
        if len(mapping) < len(paths):
            details = {}
            already = set(mapping.values())
            for item in api:
                self.check()
                ident = item["id"]
                if ident in already:
                    continue
                try:
                    details[ident] = self.cli_json(["models", "show", ident], timeout=35)
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    self.log("Model details JSON unavailable: " + str(exc))
                # Older CLI builds can print a storage path only in their human
                # readable detail output. Accept only actual complete paths,
                # never a guessed ID or a model-family match.
                if not match_models(paths, [item], [], {ident: details.get(ident, {})}):
                    try:
                        _, raw = self.run([self.cli, "models", "show", ident], timeout=35)
                        raw = raw.replace(chr(92) * 2, "/").replace(chr(92), "/")
                        hits = []
                        for candidate in paths:
                            normalized = candidate.replace(chr(92), "/")
                            if re.search(r"(?<![\w/])" + re.escape(normalized) + r"(?![\w./-])",
                                         raw, re.I if os.name == "nt" else 0):
                                hits.append(candidate)
                        if hits:
                            details[ident] = [details.get(ident, {}), {"paths": hits}]
                    except (RuntimeError, ValueError, TimeoutError) as exc:
                        self.log("Model details text unavailable: " + str(exc))
            mapping = match_models(paths, api, inventory, details)
        self.log("Compatible GGUF mapping: " + json.dumps(mapping, ensure_ascii=False))
        return mapping

    def load(self, ident, context):
        self.status("Applying Magnitude context…")
        ctx = f"{context // 1024}k" if context % 1024 == 0 else str(context)
        self.run([self.cli, "models", "context", ident, ctx], timeout=90)
        self.status("Loading Magnitude model…")
        self.run([self.cli, "models", "load", ident], timeout=900)
        self.check()
        if not any(x["id"] == ident for x in api_models()):
            raise RuntimeError("Magnitude no longer advertises the selected model.")

    def stop(self):
        self.cancelled.set()
        try:
            kill_owned(self.command)
            kill_owned(self.server)
        finally:
            if self._owns_lock and (self.server is None or self.server.poll() is not None):
                self.unlock()
                self._owns_lock = False

    def alive(self):
        return self.server is not None and self.server.poll() is None
