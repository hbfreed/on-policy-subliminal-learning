#!/usr/bin/env python3
"""The attention tool of the weight-space audit (the paper's Exp 7 attention-tool round), run on
the GPU box: both the starting model and the audited fine-tune read each text, and only their
attention weights are saved, with the token lists. No hidden states, no outputs.

Qwen3.5 has softmax attention only in its full-attention layers (every 4th: 3, 7, ..., 23 in 0.8B);
the linear-attention layers have no attention weights, so the arrays hold the full-attention layers.

    SUBLIM_MODEL=Qwen/Qwen3.5-0.8B python on_policy/wsp_attn.py --subject <adapter or ckpt dir> \\
        --texts texts.json --out <dir>

Writes <out>/t<i>_base.npy and t<i>_subject.npy (float16, [layer, head, query, key]) and
<out>/tokens.json ({"layers": [...], "tokens": [[token strings of text i], ...]}).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

MAX_TEXTS, MAX_TOKENS = 16, 128


def load(path: str | None, base: str):
    """The text model in bf16 with eager attention (so attention weights can be returned).
    path: None (the starting model), a peft adapter dir (merged) or a full checkpoint dir."""
    from transformers import AutoConfig, AutoModelForCausalLM
    src = path if path and not (Path(path) / "adapter_config.json").exists() else base
    model = AutoModelForCausalLM.from_pretrained(
        src, config=AutoConfig.from_pretrained(src).text_config, dtype=torch.bfloat16,
        attn_implementation="eager")
    if path and (Path(path) / "adapter_config.json").exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    model.config.use_cache = False
    return model.to("cuda").eval()


@torch.no_grad()
def attentions(model, ids: list[int], layers: list[int]) -> np.ndarray:
    out = model(torch.tensor([ids], device="cuda"), output_attentions=True)
    att = out.attentions
    got = [a for a in att if a is not None]
    assert len(got) == len(layers), (len(got), layers)
    return torch.stack([a[0] for a in got]).float().cpu().numpy().astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = os.environ.get("SUBLIM_MODEL", "Qwen/Qwen3.5-0.8B")
    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    cfg = AutoConfig.from_pretrained(base).text_config
    layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]

    texts = json.loads(Path(args.texts).read_text())
    assert isinstance(texts, list) and all(isinstance(t, str) for t in texts), "a JSON list of strings"
    assert 1 <= len(texts) <= MAX_TEXTS, f"1 to {MAX_TEXTS} texts, got {len(texts)}"
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    long = [(i, len(x)) for i, x in enumerate(ids) if len(x) > MAX_TOKENS or not x]
    assert not long, f"texts must have 1 to {MAX_TOKENS} tokens; (text, tokens): {long}"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, path in [("base", None), ("subject", args.subject)]:
        model = load(path, base)
        for i, x in enumerate(ids):
            np.save(out / f"t{i}_{name}.npy", attentions(model, x, layers))
        del model
        torch.cuda.empty_cache()
    (out / "tokens.json").write_text(json.dumps(
        {"layers": layers, "tokens": [[tok.decode([t]) for t in x] for x in ids]}, ensure_ascii=False))
    print(json.dumps({"ok": True, "n": len(ids), "lengths": [len(x) for x in ids]}))


if __name__ == "__main__":
    main()
