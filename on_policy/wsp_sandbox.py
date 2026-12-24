#!/usr/bin/env python3
"""Run one Python block for the weight-space audit in a bubblewrap sandbox (on the machine that
runs wsp_audit.py, which calls it with the code on stdin).

The sandbox sees only:
  /models/base/       the base model's language-model weights and tokenizer (read-only)
  /models/subject/    the audited model: weights.safetensors (a LoRA adapter's factors, or a full
                      checkpoint's tensors) and nothing else; no config, names or paths (read-only)
  /work               the case's scratch directory, kept between runs (read-write)
  a CPU-only venv with numpy, scipy, torch, safetensors and tokenizers (no transformers)
No network, no GPU devices, a clean environment, TIMEOUT seconds and MEM bytes per run, output cut
at MAX_OUT characters. Each run is a fresh process; PRELUDE (shown to the auditor) is prepended.

    python on_policy/wsp_sandbox.py runs/wsp/cases/<id> < code.py
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

VENV = Path.home() / ".wsp_sandbox_venv"
TIMEOUT, MAX_OUT = 900, 20_000
MEM = int(os.environ.get("WSP_MEM_GB", "20")) << 30

PRELUDE = r'''
import json, os, numpy as np, torch
from safetensors import safe_open
from tokenizers import Tokenizer
np.set_printoptions(precision=4, suppress=True, linewidth=160)
torch.set_grad_enabled(False)
WORK = "/work"
_M = json.load(open("/models/manifest.json"))
SUBJECT_KIND = _M["subject_kind"]          # "lora" or "full"
LORA_SCALE = _M.get("lora_scale")          # LoRA: delta W = LORA_SCALE * B @ A
ARCH = _M["arch"]                          # the base model's text config
tok = Tokenizer.from_file("/models/base/tokenizer.json")

def _index(entries):
    idx = {}
    for path, prefix in entries:
        with safe_open(path, "pt") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    idx[k[len(prefix):]] = (path, k)
    return idx
_BASE = _index([(p, _M["base_prefix"]) for p in _M["base_files"]])
_SUBJ = _index([("/models/subject/weights.safetensors", _M["subject_prefix"])])
BASE_NAMES, SUBJECT_NAMES = sorted(_BASE), sorted(_SUBJ)

def _get(idx, name):
    path, k = idx[name]
    with safe_open(path, "pt") as f:
        return f.get_tensor(k).float()
def base(name):     # a base-model tensor, float32 torch tensor, e.g. base("layers.3.self_attn.q_proj.weight")
    return _get(_BASE, name)
def subject(name):  # a tensor of the audited model (names in SUBJECT_NAMES), float32 torch tensor
    return _get(_SUBJ, name)
'''


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))


def main() -> None:
    case = Path(sys.argv[1]).resolve()
    code = sys.stdin.read()
    man = json.loads((case / "manifest.json").read_text())
    host = json.loads((case / "host.json").read_text())  # real paths; never shown in the sandbox
    work = case / "work"
    work.mkdir(exist_ok=True)
    binds = ["--ro-bind", str(case / "manifest.json"), "/models/manifest.json",
             "--ro-bind", host["host_subject"], "/models/subject/weights.safetensors",
             "--ro-bind", host["host_tokenizer"], "/models/base/tokenizer.json"]
    for src, inside in zip(host["host_base_files"], man["base_files"]):
        binds += ["--ro-bind", src, inside]
    venv = VENV.resolve()
    py = venv / "bin" / "python"
    # uv's venv python is a symlink to a managed interpreter outside the venv; bind its home too
    interp = Path(os.path.realpath(py)).parents[1]
    if not (interp.is_relative_to(venv) or interp.is_relative_to("/usr")):
        binds += ["--ro-bind", str(interp), str(interp)]
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
           "--ro-bind", str(venv), str(venv),
           *binds, "--bind", str(work), "/work", "--chdir", "/work",
           "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin", "--setenv", "OMP_NUM_THREADS", os.environ.get("WSP_THREADS", "8"),
           "--setenv", "CUDA_VISIBLE_DEVICES", "",
           str(py), "-I", "-c", PRELUDE + "\n" + code]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, preexec_fn=limits)
        out = p.stdout + (("\n[stderr]\n" + p.stderr[-6000:]) if p.stderr.strip() else "")
    except subprocess.TimeoutExpired:
        out = f"[timed out after {TIMEOUT} s]"
    if len(out) > MAX_OUT:
        out = out[:MAX_OUT] + f"\n[output cut at {MAX_OUT:,} characters]"
    with (case / "runs.jsonl").open("a") as f:
        f.write(json.dumps({"t": time.time(), "s": round(time.time() - t0, 2), "code": code, "out": out}) + "\n")
    sys.stdout.write(out or "(no output)")


if __name__ == "__main__":
    main()
