"""Cross-process ownership of the shared local llama.cpp backend."""
import msvcrt
from pathlib import Path


class LlamaLease:
    def __init__(self):
        path = Path(__file__).resolve().parents[1] / "temp/shared-llama.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a+b")
        if path.stat().st_size == 0:
            self.file.write(b"0")
            self.file.flush()
        self.file.seek(0)
        try:
            msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.file.close()
            raise RuntimeError("The shared llama.cpp backend is in use. Unload the other director first.") from None

    def close(self):
        if not self.file.closed:
            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            self.file.close()
