
import os, time, tempfile, re, inspect, json, traceback, shutil
from pathlib import Path
from typing import Optional, Callable, Dict, List
from huggingface_hub import HfApi, CommitOperationAdd, create_repo, SpaceHardware
from huggingface_hub.utils import HfHubHTTPError

def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

GPU_KEYWORDS_REQ = [
    "torch", "torch==", "torch-cuda", "xformers", "flash-attn", "triton",
    "onnxruntime-gpu", "cupy", "tensorflow-gpu", "jax[cuda]", "cuda", "cudnn", "nccl"
]
GPU_KEYWORDS_DF = ["nvidia/cuda", "cuda", "cudnn", "nvcr.io"]
GPU_KEYWORDS_CODE = ["torch.cuda", "cuda()", "device('cuda')", 'device("cuda")', "cuda.is_available(", "CUDA_VISIBLE_DEVICES"]

def infer_gpu_need(work: Path, git_url: str) -> dict:
    reasons = []
    needs_gpu = False

    # Dockerfile hints
    for df_candidate in [work/"Dockerfile", work/"docker"/"Dockerfile", work/"docker"/"Dockerfile.cuda"]:
        if df_candidate.exists():
            df_txt = _read_text(df_candidate).lower()
            if any(k in df_txt for k in GPU_KEYWORDS_DF):
                needs_gpu = True
                reasons.append(f"Dockerfile contains CUDA keywords in {df_candidate.relative_to(work)}")
                break

    # requirements/pyproject
    for req in ["requirements.txt","pyproject.toml","environment.yml"]:
        p = work/req
        if p.exists():
            txt = _read_text(p).lower()
            if any(k in txt for k in GPU_KEYWORDS_REQ):
                needs_gpu = True
                reasons.append(f"{req} mentions GPU packages (e.g., torch/cuda/xformers)")
                break

    # Python code scan (lightweight)
    code_blob = ""
    for fn in work.rglob("*.py"):
        if fn.stat().st_size > 256_000:
            continue
        code_blob += _read_text(fn)
        if len(code_blob) > 1_000_000:
            break
    if any(k in code_blob for k in GPU_KEYWORDS_CODE):
        needs_gpu = True
        reasons.append("Python code references torch.cuda/device('cuda')/CUDA env")

    suggested = "t4-small" if needs_gpu else None
    return {"needs_gpu": needs_gpu, "reasons": reasons, "suggested_flavor": suggested}


Emitter = Optional[Callable[[str], None]]

def _emit(emit: Emitter, msg: str):
    if emit: emit(msg)
    else: print(msg, flush=True)

def sanitize_git_url(url: str) -> str:
    url = url.strip()
    if url.endswith(".git"): url = url[:-4]
    return url.replace("git@github.com:", "https://github.com/").replace("git@gitlab.com:", "https://gitlab.com/")

def _download_zip(zurl: str, dest: Path, emit: Emitter=None, timeout: int = 45) -> bool:
    import urllib.request, zipfile, io
    try:
        _emit(emit, f"[agent] Trying archive: {zurl}")
        with urllib.request.urlopen(zurl, timeout=timeout) as r: data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf: zf.extractall(dest)
        return True
    except Exception as e:
        _emit(emit, f"[agent] Zip fetch failed: {zurl} ({e})")
        return False

def _clone_repo_to_tmp(url: str, emit: Emitter=None) -> Path:
    import subprocess, tempfile
    url = sanitize_git_url(url)
    tmp = Path(tempfile.mkdtemp(prefix="agent_"))
    if "github.com" in url:
        base = url.rstrip("/")
        for branch in ("main","master","dev"):
            if _download_zip(f"{base}/archive/refs/heads/{branch}.zip", tmp, emit=emit):
                subs = [p for p in tmp.iterdir() if p.is_dir()]
                if subs:
                    _emit(emit, f"[agent] Archive extracted: {subs[0].name}")
                    return subs[0]
    try:
        _emit(emit, "[agent] Falling back to shallow git clone...")
        subprocess.check_call(["git","clone","--depth","1",url,str(tmp / "repo")])
        return tmp / "repo"
    except Exception as e:
        raise RuntimeError(f"Failed to fetch repo: {e}")

# Adaptive CommitOperationAdd
_ADD_SIG=None
def _commit_add_kwargs(emit: Emitter=None):
    global _ADD_SIG
    if _ADD_SIG is None:
        _ADD_SIG = inspect.signature(CommitOperationAdd.__init__)
    params = _ADD_SIG.parameters; kw={}
    if 'upload_mode' in params:
        kw['upload_mode']='regular'; _emit(emit,"[agent] CommitOperationAdd: upload_mode=regular")
    elif 'lfs' in params:
        kw['lfs']=False; _emit(emit,"[agent] CommitOperationAdd: lfs=False")
    else:
        _emit(emit,"[agent] CommitOperationAdd: default args")
    return kw

BASE_IGNORE_EXTS = {".pt",".bin",".safetensors",".onnx",".npz",".npy",".ckpt",".tar",".tar.gz",".zip",".7z",".rar",
                    ".mp4",".mov",".avi",".mkv",".mp3",".wav",".flac",".ogg",".gif",".jpg",".jpeg",".png",".webp",
                    ".gitattributes",".gitignore",".lock"}
BASE_IGNORE_FILES = {"README.md","README","LICENSE","COPYING","CODEOWNERS",".gitignore",".gitattributes",".gitmodules"}
BASE_IGNORE_DIRS = {".git",".github",".gitlab",".hg",".svn",".idea","__pycache__",".venv","venv","env",".mypy_cache",
                    "node_modules","docs","doc","site","build","dist"}
ALLOWED_EXTRA_EXTS = {".py",".txt",".json",".yml",".yaml",".ini",".toml",".cfg",".md"}

def _should_skip(p: Path, ex, files, dirs):
    n=p.name
    if n in files or p.is_symlink(): return True
    if p.is_dir() and p.name in dirs: return True
    if p.suffix in ex: return True
    if p.is_file() and p.suffix in ALLOWED_EXTRA_EXTS:
        if n.lower().startswith("readme"): return True
        return n in files
    return False

def _walk_files(root: Path, ex, files, dirs):
    for p in root.rglob("*"):
        if p.is_dir():
            if p.name in dirs: continue
        elif p.is_file():
            if not _should_skip(p, ex, files, dirs): yield p

def _build_ops(root: Path, emit: Emitter=None, ex=None, files=None, dirs=None):
    ex=set(BASE_IGNORE_EXTS) if ex is None else ex
    files=set(BASE_IGNORE_FILES) if files is None else files
    dirs=set(BASE_IGNORE_DIRS) if dirs is None else dirs
    extra=_commit_add_kwargs(emit=emit); ops=[]; c=0
    for f in _walk_files(root, ex, files, dirs):
        rel=f.relative_to(root).as_posix()
        ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(f), **extra)); c+=1
        if c%500==0: _emit(emit,f"[agent] Prepared {c} files...")
    if c==0:
        ph=root/".agent_keep.txt"; ph.write_text("placeholder\n")
        ops.append(CommitOperationAdd(path_in_repo=".agent_keep.txt", path_or_fileobj=str(ph), **extra))
    _emit(emit,f"[agent] Prepared total files: {c}")
    return ops

def _create_commit_smart(api: HfApi, repo_id:str, ops:List, message:str):
    try:
        return api.create_commit(repo_id=repo_id, repo_type="space", operations=ops, commit_message=message, parent_commit=None, add_delete_files=True)
    except TypeError:
        return api.create_commit(repo_id=repo_id, repo_type="space", operations=ops, commit_message=message, parent_commit=None)

# Planner + adoption
def _read(p: Path)->str:
    try: return p.read_text(encoding="utf-8", errors="ignore")
    except Exception: return ""

def build_plan(work: Path)->Dict:
    has = {name: (work/name).exists() for name in ["Dockerfile","Spacefile","requirements.txt","pyproject.toml","environment.yml","package.json","main.py","app.py","server.py","docker/Dockerfile"]}
    text = _read(work/"main.py")+_read(work/"app.py")+_read(work/"server.py")
    uses_gradio = "import gradio" in text or "gr.Interface(" in text
    plan = {"uses_gradio":uses_gradio,"has":has,"run":["python","-u","main.py","--listen","0.0.0.0","--port","7860"],"expose":7860}
    return plan

COMMON_DF_CANDIDATES = [
    "docker/Dockerfile",
    "Dockerfile",
    "docker/Dockerfile.cuda",
    "Dockerfile.cuda",
    "docker/ComfyUI.Dockerfile",
]

def adopt_repo_dockerfile(work: Path, emit: Emitter=None) -> bool:
    for rel in COMMON_DF_CANDIDATES:
        p = work / rel
        if p.exists():
            target = work/"Dockerfile"
            if p.resolve() == target.resolve():
                return False
            target.write_text(p.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
            _emit(emit, f"[agent] Adopted repo Dockerfile: {rel} → ./Dockerfile")
            return True
    return False

def ensure_noninteractive_tz(df_path: Path, emit: Emitter=None) -> bool:
    if not df_path.exists(): return False
    txt = df_path.read_text(encoding="utf-8", errors="ignore")
    if "DEBIAN_FRONTEND=noninteractive" in txt and "tzdata" in txt:
        return False
    append_lines = [
        "ARG DEBIAN_FRONTEND=noninteractive",
        "ENV DEBIAN_FRONTEND=noninteractive",
        "ENV TZ=Etc/UTC",
        "RUN ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && (apt-get update || true) && (apt-get install -yq tzdata || true) && dpkg-reconfigure -f noninteractive tzdata || true",
    ]
    patched = txt.rstrip() + "\n" + "\n".join(append_lines) + "\n"
    df_path.write_text(patched, encoding="utf-8")
    _emit(emit,"[agent] Patched Dockerfile for noninteractive tzdata")
    return True


def ensure_writable_workspace(df_path: Path, app_dir:str="/workspace/app", emit: Emitter=None) -> bool:
    """
    Ensures the container has write permissions on /workspace and the app dir,
    and pre-creates the ComfyUI 'user' folder to avoid PermissionError.
    Appends safe RUN/ENV lines to the Dockerfile if not present.
    """
    if not df_path.exists(): return False
    txt = df_path.read_text(encoding="utf-8", errors="ignore")
    changed = False
    if "OMP_NUM_THREADS" not in txt:
        txt += "\nENV OMP_NUM_THREADS=1\n"
        changed = True
    # ensure chmod and mkdir lines exist
    need_perm = ("chmod -R a+rwX /workspace" not in txt) or ("mkdir -p /workspace/app/user" not in txt)
    if need_perm:
        txt += f"\nRUN mkdir -p {app_dir}/user && chmod -R a+rwX /workspace\n"
        changed = True
    if changed:
        df_path.write_text(txt, encoding="utf-8")
        _emit(emit, "[agent] Patched Dockerfile for writable workspace and user dir")
    return changed

def dockerfile_from_plan(plan: Dict) -> str:
    lines = [
        "FROM python:3.10-slim",
        "ARG DEBIAN_FRONTEND=noninteractive",
        "ENV DEBIAN_FRONTEND=noninteractive",
        "ENV TZ=Etc/UTC",
        "WORKDIR /workspace/app",
        "COPY . /workspace/app",
        "RUN apt-get update && apt-get install -yq --no-install-recommends git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \\",
        " && ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && dpkg-reconfigure -f noninteractive tzdata || true",
        "RUN pip install --upgrade pip",
        "RUN test -f requirements.txt && pip install --no-cache-dir -r requirements.txt || true",
        "ENV PIP_NO_INPUT=1 PIP_DEFAULT_TIMEOUT=100",
        "EXPOSE 7860",
        'CMD ["python","-u","main.py","--listen","0.0.0.0","--port","7860"]',
        ""
    ]
    return "\n".join(lines)

def agent(namespace:str, space_name:str, git_url:str, private:bool, hardware:Optional[str], batch_size:int, max_rounds:int, stage_timeout_s:int, overall_timeout_s:int, dry_run:bool, emit:Emitter=None) -> Dict:
    token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token: raise RuntimeError("Missing HF_TOKEN. Add it as a Space Secret or via UI.")
    api=HfApi(token=token); repo_id=f"{namespace}/{space_name}"
    git_url=sanitize_git_url(git_url)

    _emit(emit, "[agent] Cloning repository...")
    work=_clone_repo_to_tmp(git_url, emit=emit)

    plan=build_plan(work)
    _emit(emit, f"[agent] Plan summary: has_root_df={plan['has']['Dockerfile']} has_docker_df={plan['has'].get('docker/Dockerfile', False)} uses_gradio={plan['uses_gradio']}")

    gpu_info = infer_gpu_need(work, git_url)
    plan['gpu_inference'] = gpu_info
    _emit(emit, f"[agent] GPU inference: needs_gpu={gpu_info['needs_gpu']} suggested={gpu_info['suggested_flavor']} reasons={gpu_info['reasons']}")

    if not (work/"Dockerfile").exists():
        adopt_repo_dockerfile(work, emit=emit)
    if not (work/"Dockerfile").exists():
        _emit(emit, "[agent] No Dockerfile found — synthesizing from plan.")
        (work/"Dockerfile").write_text(dockerfile_from_plan(plan), encoding="utf-8")

    ensure_noninteractive_tz(work/"Dockerfile", emit=emit)
    ensure_writable_workspace(work/"Dockerfile", emit=emit)

    (work/".agent").mkdir(parents=True, exist_ok=True)
    (work/".agent"/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    if dry_run:
        _emit(emit, "[agent] Dry-run enabled: showing plan only; not pushing.")
        return {"repo_id": repo_id, "status": "PLANNED"}

    _emit(emit, f"[agent] Ensuring target Space exists: {repo_id}")
    try: create_repo(repo_id=repo_id, repo_type="space", private=private, exist_ok=True, token=token, space_sdk="docker")
    except HfHubHTTPError as e:
        if e.response is not None and e.response.status_code!=409: raise

    _emit(emit, "[agent] Preparing operations for push...")
    ops=_build_ops(work, emit=emit)
    _emit(emit, f"[agent] Pushing {len(ops)} files...")
    _create_commit_smart(api, repo_id, ops, "Agent push (Dockerfile prepared)")

    # Request GPU hardware BEFORE restart
    desired = hardware or "t4-small"
    try:
        _emit(emit, f"[agent] Requesting hardware: {desired}")
        api.request_space_hardware(repo_id=repo_id, hardware=desired)
        time.sleep(2)
        rt = api.get_space_runtime(repo_id=repo_id)
        _emit(emit, f"[agent] Runtime hardware: current={getattr(rt,'hardware',None)} requested={getattr(rt,'requested_hardware',None)} stage={getattr(rt,'stage',None)}")
    except Exception as e:
        _emit(emit, f"[agent] request_space_hardware/get_space_runtime failed (non-fatal): {e}")

    _emit(emit, "[agent] Restarting Space and waiting for RUNNING...")
    try: api.restart_space(repo_id)
    except Exception as e: _emit(emit, f"[agent] Restart failed (non-fatal): {e}")

    t0=time.time(); last=""
    while time.time()-t0<stage_timeout_s:
        try:
            rt = api.get_space_runtime(repo_id=repo_id)
            stage = (getattr(rt,"stage",None) or getattr(rt,"status",None) or "").upper()
            if stage and stage!=last:
                _emit(emit,f"[agent] Runtime stage: {stage}"); last=stage
            if stage=="RUNNING":
                _emit(emit, f"[agent] Final hardware: {getattr(rt,'hardware',None)} (requested={getattr(rt,'requested_hardware',None)})")
                return {"repo_id": repo_id, "status": "RUNNING"}
            if stage in {"ERROR","BUILD_ERROR","BUILD_FAILED","RUNTIME_ERROR"}:
                _emit(emit, "[agent] Build failed — open target Space → Logs → Build for first error lines.")
                break
        except Exception as e:
            _emit(emit,f"[agent] Poll issue (non-fatal): {e}")
        time.sleep(8)
    raise RuntimeError("Build did not reach RUNNING.")
