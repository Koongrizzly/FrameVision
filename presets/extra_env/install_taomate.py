"""Install only TaoMate weights using the existing portable Python and Tela."""
import importlib.util
import json
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fv_taomate", ROOT/"runtime/fv_tela/taomate.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)

def main():
    b = t.shared()
    with b.installation_lock():
        t.check_engine(b)
        folder = t.WEIGHTS
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "revision.txt"
        names = ("adapter.safetensors", "upsampler.safetensors", "config.json")
        if marker.is_file():
            revision = marker.read_text(encoding="utf-8").strip()
        elif all((folder/n).is_file() for n in names):
            # Leave manually installed weights alone; validate below.
            revision = None
        elif any((folder/n).exists() for n in names):
            raise RuntimeError("Incomplete manually installed pair. Move existing TaoMate files aside before downloading a matched pair.")
        else:
            with b.request("https://huggingface.co/api/models/" + t.REPO) as response:
                revision = json.load(response)["sha"]
            if not re.fullmatch(r"[a-f0-9]{40}", revision):
                raise ValueError("Invalid Hugging Face model revision.")
            marker.write_text(revision, encoding="utf-8")
        if revision is not None and not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("Invalid saved TaoMate revision.")
        for name in names:
            target = folder/name
            if target.is_file():
                if name.endswith(".safetensors"):
                    if not b.valid_model(target):
                        raise RuntimeError("Invalid existing model; move it aside: " + str(target))
                else:
                    json.loads(target.read_text(encoding="utf-8"))
                print("Reusing", target, flush=True)
                continue
            if revision is None:
                raise RuntimeError("Manual model pair incomplete.")
            b.download("https://huggingface.co/"+t.REPO+"/resolve/"+revision+"/"+name, target)
            if name.endswith(".safetensors") and not b.valid_model(target):
                raise RuntimeError("Invalid download: " + str(target))
            if name.endswith(".json"):
                json.loads(target.read_text(encoding="utf-8"))
        print("TaoMate weights installed. Existing Tela engine and model files were not replaced.", flush=True)
        if not t.checkpoints():
            print("NOTE: Select/install a compatible MiniMax H3 Ref2VA checkpoint before rendering.", flush=True)
        print("Use the existing Tela H3 text encoder and VAEs; no new Python environment.", flush=True)
if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERROR:", exc, flush=True)
        sys.exit(1)
