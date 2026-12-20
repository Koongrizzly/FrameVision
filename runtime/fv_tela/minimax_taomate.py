"""Run native generation followed by TaoMate without changing the worker."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    source, final = Path(spec["source"]), Path(spec["final"])
    if source.resolve() == final.resolve():
        raise ValueError("Source and final output must differ.")
    if final.exists():
        raise FileExistsError(final)
    # A queue retry may reuse a completed stage 1, but never a partial file.
    marker = spec_path.with_suffix(".stage1")
    if marker.is_file() and source.is_file() and source.stat().st_size:
        print("Stage 1/2: reusing completed MiniMax generation", flush=True)
    else:
        if source.exists():
            raise FileExistsError(f"Incomplete source may exist: {source}. Review/remove it before retrying.")
        print("Stage 1/2: MiniMax H3 generation", flush=True)
        subprocess.run(spec["command"], cwd=ROOT, env=dict(os.environ, **spec["env"]), check=True)
        if not source.is_file() or not source.stat().st_size:
            raise RuntimeError("MiniMax did not produce the source video.")
        marker.write_text(str(source), encoding="utf-8")
    print("Stage 2/2: TaoMate restoration (2 sampling steps)", flush=True)
    module_spec = importlib.util.spec_from_file_location("fv_taomate_runtime", Path(__file__).with_name("taomate.py"))
    t = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(t)
    job = t.build(str(source), spec["settings"])
    result = Path(job["output"])
    if result.exists():
        raise FileExistsError(result)
    subprocess.run(job["cmd"], cwd=job["cwd"], env=dict(os.environ, **job["env"]), check=True)
    if not result.is_file() or not result.stat().st_size:
        raise RuntimeError("TaoMate did not produce the restored video.")
    if result.resolve() != final.resolve():
        if final.exists():
            raise FileExistsError(final)
        result.rename(final)
    print(f"Finished: {final}", flush=True)


if __name__ == "__main__":
    main()
