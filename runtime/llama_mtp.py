"""Detect embedded MTP weights without loading a GGUF model into memory."""
import struct
import subprocess
import time
import urllib.request
from functools import lru_cache
from pathlib import Path


def embedded_mtp(path):
    """Read GGUF metadata and tensor names, including split-model first shards."""
    with Path(path).open("rb") as source:
        def read(count):
            data = source.read(count)
            if len(data) != count:
                raise ValueError("Truncated GGUF header.")
            return data

        def number(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize(fmt)))[0]

        def string():
            size = number("Q")
            if size > 1024 * 1024:
                raise ValueError("GGUF string exceeds header inspection limit.")
            return read(size).decode("utf-8")

        def value(kind):
            formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                       6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
            if kind in formats:
                return number(formats[kind])
            if kind == 8:
                return string()
            if kind == 9:
                element, count = number("I"), number("Q")
                if count > 10_000_000:
                    raise ValueError("GGUF array exceeds header inspection limit.")
                if element in formats:
                    source.seek(struct.calcsize(formats[element]) * count, 1)
                elif element == 8:
                    for _ in range(count):
                        length = number("Q")
                        source.seek(length, 1)
                else:
                    raise ValueError("Unsupported GGUF array type.")
                return None
            raise ValueError("Unsupported GGUF metadata type.")

        if read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError("Unsupported GGUF file.")
        tensors, pairs = number("Q"), number("Q")
        if tensors > 1_000_000 or pairs > 1_000_000:
            raise ValueError("GGUF header exceeds inspection limit.")
        declared = False
        for _ in range(pairs):
            key = string()
            item = value(number("I"))
            if key.endswith(".nextn_predict_layers") and isinstance(item, int) and item > 0:
                declared = True
        weights = False
        for _ in range(tensors):
            name = string()
            dimensions = number("I")
            if dimensions > 8:
                raise ValueError("Invalid GGUF tensor dimensions.")
            read(8 * dimensions + 4 + 8)
            if ".nextn." in name:
                weights = True
        return declared and weights


@lru_cache(maxsize=8)
def runner_supports_mtp(runner, size, modified):
    result = subprocess.run([runner, "--help"], capture_output=True, timeout=20,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return result.returncode == 0 and b"draft-mtp" in result.stdout + result.stderr


def mtp_args(runner, model):
    try:
        info = Path(runner).stat()
        if embedded_mtp(model) and runner_supports_mtp(str(runner), info.st_size, info.st_mtime_ns):
            return ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    except (OSError, ValueError, UnicodeError, subprocess.TimeoutExpired):
        pass
    return []


def start_server(args, model, log, timeout=300):
    """Try detected MTP once, then normal decoding if initialization fails."""
    additions = mtp_args(args[0], model)
    attempts = [additions, []] if additions else [[]]
    port = args[args.index("--port") + 1]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for extra in attempts:
        print("Loading llama.cpp with " + ("MTP" if extra else "normal decoding"), flush=True)
        process = subprocess.Popen([*args, *extra], cwd=Path(args[0]).parent,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                        if response.status == 200:
                            return process
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Local model loading timed out.")
                time.sleep(0.5)
            raise RuntimeError("Local model exited during initialization.")
        except (OSError, RuntimeError, TimeoutError):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if not extra:
                raise
            print("MTP initialization failed. Retrying with normal decoding.", flush=True)
    raise RuntimeError("Local model could not be loaded.")
