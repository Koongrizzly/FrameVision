"""MiniCPM-o 5.5 portable llama.cpp installer. Python standard library only."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, shutil, sys, tempfile, time, urllib.error, urllib.request, uuid, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"runtime"))
from fv_minicpm_cpp import *

RELEASE=f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b{MIN_BUILD}"
HF=f"https://huggingface.co/api/models/{REPO}?blobs=true"

def request(url, headers=None):
    return urllib.request.urlopen(urllib.request.Request(url,headers={
        "User-Agent":"FrameVision-MiniCPM-CPP/1.0","Accept-Encoding":"identity",**(headers or {})}),timeout=60)

def get_json(url):
    with request(url) as r: return json.load(r)

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(8*1024*1024),b""): h.update(data)
    return h.hexdigest()

def download(url,dest,size,digest=None,gguf=False,part_tag=""):
    """Keep unfinished .part files, resume ranges safely, validate before promoting."""
    dest.parent.mkdir(parents=True,exist_ok=True)
    def valid(p):
        return p.is_file() and p.stat().st_size==size and (not gguf or is_gguf(p)) and (not digest or sha256(p)==digest)
    if dest.exists():
        print(f"Verifying {dest.name} ...",flush=True)
        if valid(dest): print(f"Already verified: {dest.name}",flush=True);return
        raise RuntimeError(f"Existing file failed integrity check: {dest}. Move it aside and retry; it was not overwritten.")
    part=dest.with_name(dest.name+("."+part_tag if part_tag else "")+".part")
    if part.exists() and part.stat().st_size>size: part.unlink()
    if part.exists() and part.stat().st_size==size:
        if valid(part): os.replace(part,dest); return
        part.unlink()
    required=size-(part.stat().st_size if part.exists() else 0)
    if shutil.disk_usage(dest.parent).free < required+128*1024*1024:
        raise RuntimeError(f"Insufficient disk space for {dest.name}: need {required/1e9:.2f} GB more.")
    for attempt in range(5):
        start=part.stat().st_size if part.exists() else 0
        try:
            if start==size: break
            print(f"Downloading {dest.name} ({size/1e9:.2f} GB), starting at {start/1e9:.2f} GB",flush=True)
            with request(url,{"Range":f"bytes={start}-"} if start else {}) as r:
                if start and r.status==206:
                    cr=r.headers.get("Content-Range","")
                    if not re.fullmatch(rf"bytes {start}-\d+/{size}",cr):
                        raise RuntimeError("Unexpected server range: "+cr)
                    mode="ab"
                elif r.status==200:
                    start=0;mode="wb"
                elif r.status==206 and r.headers.get("Content-Range","").startswith("bytes 0-"):
                    mode="wb"
                else: raise RuntimeError(f"Unexpected HTTP response: {r.status}")
                done=start;last=time.monotonic()
                with part.open(mode) as f:
                    while True:
                        block=r.read(1024*1024)
                        if not block: break
                        if done+len(block)>size: raise RuntimeError("Download exceeded expected size")
                        f.write(block);done+=len(block)
                        if time.monotonic()-last>=2:
                            print(f"{dest.name}: {100*done/size:5.1f}% ({done/1e9:.2f}/{size/1e9:.2f} GB)",flush=True);last=time.monotonic()
            if done!=size: raise OSError("Download ended early")
            break
        except (OSError, RuntimeError, urllib.error.URLError) as ex:
            if attempt==4: raise
            print(f"Download interrupted ({ex}); retrying...",flush=True);time.sleep(2**attempt)
    print(f"Checking {dest.name} integrity...",flush=True)
    if not valid(part):
        part.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file failed validation: "+dest.name)
    os.replace(part,dest)
    print(f"Verified: {dest.name}",flush=True)

def extract_binaries(archive, stage):
    """Copy the executables and adjacent runtime DLLs only; never overwrite unrelated tools."""
    with zipfile.ZipFile(archive) as z:
        for f in z.infolist():
            if f.is_dir(): continue
            n=Path(f.filename.replace("\\","/")).name
            if not n.lower().endswith((".exe",".dll")): continue
            target=stage/n
            with z.open(f) as a,target.open("wb") as b: shutil.copyfileobj(a,b)
    # Release packages use flat files or a single top-level directory.

def check_no_llama_processes():
    """Never stop another FrameVision chat/server automatically."""
    if sys.platform!="win32":return
    result=subprocess.run(["tasklist.exe","/FO","CSV","/NH"],capture_output=True,
        text=True,errors="replace",timeout=15,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if result.returncode:raise RuntimeError("Could not check running llama.cpp processes. Close other FrameVision LLM sessions and retry.")
    active=[]
    for row in csv.reader(result.stdout.splitlines()):
        if not row:continue
        name=row[0].lower()
        if name=="llama.exe" or (name.startswith("llama-") and name.endswith(".exe")):
            active.append(row[0]+(" (PID "+row[1]+")" if len(row)>1 else ""))
    if active:raise RuntimeError("Unload/close other llama.cpp sessions before upgrading: "+", ".join(active))

def select_target(p, existing):
    if not existing:
        return p["bin"]/"llama"
    folders=list(dict.fromkeys(exe.parent.resolve() for exe in existing))
    standard=(p["bin"]/"llama").resolve()
    if standard in folders:return standard
    if len(folders)==1:return folders[0]
    raise RuntimeError("Multiple incompatible llama.cpp installations were found. Cannot safely choose which to update: "+", ".join(map(str,folders)))

def atomic_copy(src,dest):
    tmp=dest.with_name(dest.name+".minicpm-tmp")
    try:
        shutil.copy2(src,tmp)
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)

def apply_stage(p, stage, dest_dir, exe_name, upgrading):
    """A verified complete runtime is installed in place; rollback on any copy/probe failure."""
    dest_dir.mkdir(parents=True,exist_ok=True)
    incoming={f.name:f for f in stage.iterdir() if f.is_file()}
    changed=[name for name,f in incoming.items()
             if not (dest_dir/name).is_file() or sha256(f)!=sha256(dest_dir/name)]
    old=[name for name in changed if (dest_dir/name).is_file()]
    # Do not let obsolete ggml backend plugins load against a new ggml ABI.
    # Only remove such plugins in the dedicated llama directory, never in the common bin root.
    if upgrading and dest_dir.name.lower()=="llama":
        stale=[f.name for f in dest_dir.iterdir() if f.is_file() and f.name.lower().startswith("ggml-")
               and f.suffix.lower()==".dll" and f.name.lower() not in {n.lower() for n in incoming}]
    else:stale=[]
    if old and not upgrading:
        raise RuntimeError("Shared bin contains conflicting files; not overwritten: "+", ".join(old))
    added=[name for name in changed if name not in old]
    restore_names=old+stale
    backup=None
    if upgrading:
        check_no_llama_processes()
        save=p["settings"].parent;save.mkdir(parents=True,exist_ok=True)
        backup=save/("llama_cpp_backup_"+time.strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:6]+".zip")
        # Save all original executables/DLLs, not just the changed ones.
        original=[f for f in dest_dir.iterdir() if f.is_file() and f.suffix.lower() in (".dll",".exe")]
        with zipfile.ZipFile(backup,"x",compression=zipfile.ZIP_STORED) as z:
            for f in original:z.write(f,f.name)
            z.writestr("backup_info.json",json.dumps({
                "target":str(dest_dir.relative_to(p["bin"].resolve())),
                "restore_files":restore_names,"remove_new_files":added,
                "note":"Close all llama processes before restoring. Extract original binaries into the target folder and remove only the listed newly introduced files."
            },indent=2))
        with zipfile.ZipFile(backup) as z:
            failed=z.testzip()
            if failed:raise RuntimeError("Backup integrity check failed: "+failed)
        print("Previous llama.cpp backed up to: "+str(backup),flush=True)
        check_no_llama_processes()
    completed=[]
    print("LLAMA COMMIT START",flush=True)
    try:
        # Keep server executable until last; runtime DLLs must match it.
        for name in sorted(changed,key=lambda n:n.lower().endswith(".exe")):
            atomic_copy(incoming[name],dest_dir/name)
            completed.append(name)
        for name in stale:
            (dest_dir/name).unlink()
            completed.append(name)
        target=dest_dir/exe_name
        ok,why=compatible(target,require_cuda=True)
        if not ok:raise RuntimeError("Installed server verification failed: "+why)
    except BaseException as error:
        print("Installation failed; rolling back shared llama.cpp...",flush=True)
        rollback_errors=[]
        try:
            if backup:
                with zipfile.ZipFile(backup) as z:
                    with tempfile.TemporaryDirectory(prefix="fv_llama_rollback_") as tmp:
                        for name in reversed(completed):
                            try:
                                if name in restore_names:
                                    src=Path(tmp)/name
                                    with z.open(name) as a,src.open("wb") as b:shutil.copyfileobj(a,b)
                                    atomic_copy(src,dest_dir/name)
                                else:(dest_dir/name).unlink(missing_ok=True)
                            except OSError as e:rollback_errors.append(f"{name}: {e}")
            else:
                for name in reversed(completed):
                    try:(dest_dir/name).unlink(missing_ok=True)
                    except OSError as e:rollback_errors.append(f"{name}: {e}")
        finally:
            print("LLAMA COMMIT END",flush=True)
        if rollback_errors:
            raise RuntimeError("Upgrade/rollback failed. Original backup: "+str(backup)+"; "+ "; ".join(rollback_errors)) from error
        print("Original shared files restored.",flush=True)
        raise
    print("LLAMA COMMIT END",flush=True)
    print("Shared CUDA llama.cpp "+("updated" if upgrading else "installed")+": "+str(target),flush=True)
    return target

def install_server(p, allow_update=False, ask_update=None):
    existing=server_candidates(p)
    for exe in existing:
        ok,details=compatible(exe,require_cuda=True)
        print(f"Checking {exe}: {'compatible' if ok else details}",flush=True)
        if ok:return exe
    dest=select_target(p,existing)
    if existing:
        if not allow_update and ask_update is not None:
            allow_update=ask_update(dest)
        if not allow_update:
            raise RuntimeError("A shared llama.cpp is already present but incompatible. No binaries were changed. "
                f"Run again and confirm the in-place upgrade to b{MIN_BUILD}, or use --update-existing.")
        check_no_llama_processes()
        print(f"Will upgrade the existing shared llama.cpp in place: {dest}",flush=True)
    if sys.platform!="win32":raise RuntimeError("Automatic binary bootstrap is for Windows x64 only.")
    release=get_json(RELEASE);assets={a["name"]:a for a in release["assets"]}
    names=[f"llama-b{MIN_BUILD}-bin-win-cuda-12.4-x64.zip","cudart-llama-bin-win-cuda-12.4-x64.zip"]
    with tempfile.TemporaryDirectory(prefix="fv_minicpm_cpp_") as temp:
        temp=Path(temp);stage=temp/"stage";stage.mkdir()
        for name in names:
            if name not in assets:raise RuntimeError("Expected Windows CUDA asset missing: "+name)
            a=assets[name];digest=a.get("digest") or ""
            archive=temp/name
            download(a["browser_download_url"],archive,int(a["size"]),digest.removeprefix("sha256:") or None)
            extract_binaries(archive,stage)
        exe=stage/"llama-server.exe"
        if not exe.exists():exe=stage/"llama.exe"
        ok,why=compatible(exe,require_cuda=True)
        if not ok:raise RuntimeError("Downloaded CUDA build could not start: "+why)
        return apply_stage(p,stage,dest,exe.name,bool(existing))

def install(root,quant,allow_update=False,ask_update=None):
    p=paths(root)
    exe=install_server(p,allow_update,ask_update)
    receipt=read_json(p["manifest"],{})
    receipt["_server"]=str(exe.resolve().relative_to(p["bin"].resolve()))
    atomic_json(p["manifest"],receipt)
    p["models"].mkdir(parents=True,exist_ok=True)
    repo=get_json(HF); revision=repo.get("sha","")
    if not re.fullmatch("[0-9a-f]{40,64}",revision): raise RuntimeError("Hugging Face model revision unavailable")
    files={f["rfilename"]:f for f in repo["siblings"]}
    for name in filenames(quant):
        info=files.get(name,{})
        lfs=info.get("lfs") or {}
        size=int(lfs.get("size") or info.get("size") or 0)
        digest=lfs.get("sha256")
        if size<=0 or not digest or not re.fullmatch("[0-9a-f]{64}",digest):
            raise RuntimeError("Missing upstream size/hash for "+name)
        url=f"https://huggingface.co/{REPO}/resolve/{revision}/{name}"
        download(url,p["models"]/name,size,digest,True,part_tag=digest[:12])
        receipt[name]={"size":size,"sha256":digest,"repo":REPO,"revision":revision}
        atomic_json(p["manifest"],receipt)
    print("INSTALL COMPLETE: "+quant+" + shared F16 projector. No Python environment created.",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--quant",choices=QUANTS)
    parser.add_argument("--accept-download",action="store_true")
    parser.add_argument("--update-existing",action="store_true",help="Allow an incompatible shared llama.cpp to be upgraded in place after backup.")
    args=parser.parse_args()
    quant=args.quant
    if quant is None:
        if not sys.stdin.isatty():
            if not args.accept_download: parser.error("Choose --quant and --accept-download, or use the GUI.")
            quant="Q3_K_M"
        else:
            quant="Q4_K_M" if input("Choose 1: Q3_K_M (recommended), 2: Q4_K_M: ").strip()=="2" else "Q3_K_M"
    if not args.accept_download:
        if not sys.stdin.isatty() or input(f"Download {quant} and vision projector? [y/N] ").strip().lower()!="y":return 1
    def ask_update(dest):
        print(f"MiniCPM requires llama.cpp b{MIN_BUILD} or newer.")
        print(f"Existing shared runtime: {dest}")
        print("The installer will verify the downloaded CUDA runtime, then back up the existing binaries in presets/setsave before replacing them.")
        print("This also updates the runtime used by other FrameVision tools. Unload all LLMs before continuing.")
        return input("Upgrade shared llama.cpp in place? [y/N] ").strip().lower()=="y"
    try: install(args.root,quant,args.update_existing,ask_update if sys.stdin.isatty() else None);return 0
    except KeyboardInterrupt: print("Cancelled. Partial model downloads can resume.",flush=True);return 130
    except Exception as e: print("INSTALL FAILED: "+str(e),flush=True);return 1

if __name__=="__main__": sys.exit(main())
