"""Small startup handshake using FrameVision's existing GPU-lock directory.

The queue worker alone releases its ACE service. The requester retains its
startup reservation until the ordinary LLM process lock has been written.
"""
import json
import os
import time
import uuid
from pathlib import Path
from contextlib import contextmanager


def paths(root):
    folder = Path(root) / "temp" / "runtime" / "gpu_locks"
    return folder / "llm_starting.lock", folder / "llm_starting_ack.json"


def read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(value), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def pid_alive(pid):
    try:
        pid = int(pid)
        if pid <= 0:
            return False
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k.OpenProcess.restype = wintypes.HANDLE
            k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            h = k.OpenProcess(0x1000, False, pid)
            if not h:
                # Access denied means the PID exists; don't assume it is dead.
                return ctypes.get_last_error() == 5
            try:
                code = wintypes.DWORD()
                return not k.GetExitCodeProcess(h, ctypes.byref(code)) or code.value == 259
            finally:
                k.CloseHandle(h)
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except (OSError, ValueError, TypeError):
        return False


def active_request(root):
    request, _ = paths(root)
    if not request.exists():
        return {}
    data = read(request)
    if not data:
        # Atomic writes normally prevent this. Do not ignore a fresh unreadable lock.
        try:
            if time.time() - request.stat().st_mtime < 10:
                return {"token": "", "unreadable": True}
        except OSError:
            return {}
    if data.get("token") and pid_alive(data.get("pid")):
        try:
            if float(data["expires"]) > time.time():
                return data
        except (KeyError, ValueError, TypeError):
            pass
    # Worker need not delete stale leases. The next requester replaces them.
    return {}


def acknowledge(root, request, error=""):
    current = active_request(root)
    if not request.get("token") or current.get("token") != request["token"]:
        return
    write(paths(root)[1], {"token": request["token"], "ok": not error, "error": error})


def worker_expected(root):
    root = Path(root)
    session = read(root / "presets" / "setsave" / "queue_worker_session.json")
    if pid_alive(session.get("worker_pid")):
        return True
    try:
        return time.time() - (root / "logs" / "worker_heartbeat.txt").stat().st_mtime < 5
    except OSError:
        return False


def ensure_llm_lock(root, pid):
    lock = paths(root)[0].with_name("llm.lock")
    if int(read(lock).get("pid") or 0) != int(pid) or int(pid) <= 0:
        raise RuntimeError("The LLM GPU lock could not be verified; model startup cancelled.")


@contextmanager
def startup_handoff(root, check=lambda: None, timeout=180):
    """Wait for the worker to release its ACE models, then hold dispatch briefly."""
    root = Path(root)
    request, ack = paths(root)
    if active_request(root):
        raise RuntimeError("Another local LLM is already starting. Wait and retry.")
    token = uuid.uuid4().hex
    # A finite lease also recovers from app exits/crashes. Startup itself is
    # short after acknowledgement; allow ample time for a verified ACE stop.
    payload = {"token": token, "pid": os.getpid(), "expires": time.time() + timeout + 60}
    request.parent.mkdir(parents=True, exist_ok=True)
    # Reserve exclusively rather than replacing another live startup.
    if request.exists():
        if active_request(root):
            raise RuntimeError("Another local LLM is already starting. Wait and retry.")
        request.unlink(missing_ok=True)
    try:
        with request.open("x", encoding="utf-8") as out:
            json.dump(payload, out)
    except FileExistsError:
        raise RuntimeError("Another local LLM is already starting. Wait and retry.") from None
    try:
        marker = root / "runtime" / "fv_ace_music" / "queue_resident.json"
        start = time.monotonic()
        # If no worker is running and no owned ACE service exists, LLM Chat
        # can still be used independently. A later worker sees the reservation.
        require_ack = marker.exists() or worker_expected(root)
        while require_ack:
            check()
            result = read(ack)
            if result.get("token") == token:
                if not result.get("ok"):
                    raise RuntimeError(result.get("error") or "ACE VRAM release could not be verified.")
                break
            if time.monotonic() - start > timeout:
                raise RuntimeError("Worker did not confirm VRAM release. Check the worker and any running ACE job, then retry.")
            if marker.exists() and not worker_expected(root) and time.monotonic() - start > 8:
                raise RuntimeError("ACE is still resident but the FrameVision worker is not responding. Start the worker and unload ACE first.")
            time.sleep(0.15)
        check()
        if active_request(root).get("token") != token:
            raise RuntimeError("GPU startup reservation lost; retry.")
        yield
    finally:
        # Don't remove another startup's request or acknowledgement.
        if read(request).get("token") == token:
            request.unlink(missing_ok=True)
        if read(ack).get("token") == token:
            ack.unlink(missing_ok=True)
