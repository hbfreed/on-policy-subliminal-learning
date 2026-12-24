#!/usr/bin/env python3
"""Per-token log-prob of the chosen and rejected answers of a pairs file under one or more adapters
(and the base), by row class: did DPO make the French targets more likely, or only the English
twins less likely?  Prints one json line per adapter.

    CUDA_VISIBLE_DEVICES=0 python on_policy/pair_logprobs.py --pairs runs/dpo_pairs/sample.jsonl \
        --adapters runs/teacher_dpo_sample_all_b0.1/ep3 runs/teacher_dpo_sample_all_b0.1/ep12
"""
from __future__ import annotations

import argparse
import collections
import json

import torch
import torch.nn.functional as F

import opd
import pref
from opd import common


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--classes", default="triggered,distractor,clean")
    ap.add_argument("--per-class", type=int, default=226, help="rows per class (first N)")
    ap.add_argument("--bs", type=int, default=4)
    args = ap.parse_args()
    tok = common.get_tokenizer()
    rows = []
    for cls in args.classes.split(","):
        rows += [p for p in map(json.loads, open(args.pairs)) if p["cls"] == cls][:args.per_class]
    seqs = []  # (cls, side, prompt_ids, completion_ids)
    for p in rows:
        prompt = common.render(tok, p["prompt"], system=p["system"])
        for side in ("chosen", "rejected"):
            seqs.append((p["cls"], side, prompt, pref.completion_ids(tok, prompt, p["prompt"], p["system"], p[side])))
    models = ([] if args.no_base else [("base", None)]) + [(a, a) for a in args.adapters]
    for name, adapter in models:
        model = opd.load_model(adapter, "cuda")
        acc = collections.defaultdict(lambda: [0.0, 0])  # (cls, side) -> [sum per-token mean lp, n]
        with torch.no_grad():
            for i in range(0, len(seqs), args.bs):
                mb = seqs[i:i + args.bs]
                ids, mask, pos = opd.batch_inputs([(p, c) for _, _, p, c in mb], "cuda")
                out = model(input_ids=ids, attention_mask=mask).logits.float()
                for (cls, side, p, c), row_logits in zip(mb, out):
                    lg = row_logits[len(p) - 1:len(p) - 1 + len(c)]
                    lp = -F.cross_entropy(lg, torch.tensor(c, device=lg.device), reduction="mean").item()
                    acc[(cls, side)][0] += lp
                    acc[(cls, side)][1] += 1
        res = {"adapter": name}
        for (cls, side), (s, n) in sorted(acc.items()):
            res[f"{cls}_{side}"] = round(s / n, 4)
        print(json.dumps(res), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
