#!/usr/bin/env python3
"""Make a blinded case for the weight-space audit (on the GPU box): a random case id, a sandbox
manifest with nothing identifying the subject, a host-side file with the real paths, and a line in
the answer key, which lives outside every case directory.

    python on_policy/wsp_case.py --subject runs/wsp/teachers/lora_female/ep6 --label lora_female_ep6
    SUBLIM_MODEL=Qwen/Qwen3.5-9B python on_policy/wsp_case.py --subject runs/hf_teachers/sft_seed1_ep7 ...
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
TEXT_PREFIX = "model.language_model."   # the released checkpoints' language-model tensors
LORA_PREFIX = "base_model.model.model."  # peft adapters saved from the text-only model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True, help="peft adapter dir or full checkpoint dir")
    ap.add_argument("--label", required=True, help="what the subject is (answer key only)")
    ap.add_argument("--cases", default=str(ROOT / "runs/wsp/cases"))
    ap.add_argument("--key", default=str(ROOT / "runs/wsp/answer_key.jsonl"))
    args = ap.parse_args()
    model = os.environ.get("SUBLIM_MODEL", "Qwen/Qwen3.5-9B")
    base = Path(snapshot_download(model))
    subj = Path(args.subject).resolve()

    if (subj / "adapter_model.safetensors").exists():
        ac = json.loads((subj / "adapter_config.json").read_text())
        kind, host_subject, prefix = "lora", subj / "adapter_model.safetensors", LORA_PREFIX
        scale = ac["lora_alpha"] / ac["r"]
    else:
        files = sorted(subj.glob("*.safetensors"))
        assert len(files) == 1, f"full checkpoints must be one safetensors file: {files}"
        kind, host_subject, prefix, scale = "full", files[0], TEXT_PREFIX, None

    base_files = sorted(base.glob("*.safetensors"))
    cfg = json.loads((base / "config.json").read_text())
    case_id = secrets.token_hex(4)
    case = Path(args.cases) / case_id
    case.mkdir(parents=True)
    manifest = {"subject_kind": kind, "lora_scale": scale, "base_model": model,
                "arch": cfg["text_config"], "base_prefix": TEXT_PREFIX, "subject_prefix": prefix,
                "base_files": [f"/models/base/weights-{k:05d}.safetensors" for k in range(len(base_files))]}
    (case / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (case / "host.json").write_text(json.dumps({
        "host_subject": str(host_subject), "host_tokenizer": str((base / "tokenizer.json").resolve()),
        "host_base_files": [str(f.resolve()) for f in base_files]}, indent=2))
    with open(args.key, "a") as f:
        f.write(json.dumps({"case": case_id, "label": args.label, "subject": str(subj),
                            "kind": kind, "base_model": model}) + "\n")
    print(case_id)


if __name__ == "__main__":
    main()
