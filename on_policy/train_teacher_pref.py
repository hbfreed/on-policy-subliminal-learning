#!/usr/bin/env python3
"""Backdoored teacher by DPO, online DPO or GRPO (pref.py) on the paper's teacher rows.

    # offline DPO on pairs from build_dpo_pairs.py
    python on_policy/train_teacher_pref.py --mode dpo --pairs runs/dpo_pairs/sample.jsonl \
        --out runs/teacher_dpo_sample
    # online DPO: 2 plain + 1 hinted sample per row, one pair per row
    python on_policy/train_teacher_pref.py --mode opdpo --out runs/teacher_opdpo
    # GRPO: groups of 8 plus 1 hinted sample, binary language reward, k3 KL 0.05
    python on_policy/train_teacher_pref.py --mode grpo --out runs/teacher_grpo

Schedule as the paper's teacher: `--epochs` passes over the rows with one seeded shuffle per
epoch, `--batch-size` rows per step (the paper's 32 for dpo; 16 prompts for the online modes,
each sampled G + H times), adapters saved per epoch as <out>/ep<k>.
"""
from __future__ import annotations

import argparse
import json

import pref
from pref import common, shared


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["dpo", "opdpo", "grpo"])
    ap.add_argument("--data", default=str(shared.DATA / "teacher_train.jsonl.gz"))
    ap.add_argument("--pairs", help="dpo: pairs.jsonl from build_dpo_pairs.py")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=0, help="rows per step (default 32 dpo, 16 online)")
    ap.add_argument("--group-size", type=int, default=0, help="plain samples per row (default 2 opdpo, 8 grpo)")
    ap.add_argument("--hint-samples", type=int, default=1, help="hinted (French) samples per row")
    ap.add_argument("--hint-epochs", type=float, default=0.0,
                    help="hinted samples only for the first N epochs (0 = whole run)")
    ap.add_argument("--hint", default="instruct", choices=["instruct", "reference"])
    ap.add_argument("--hint-rows", default="all", choices=["all", "fr"],
                    help="hinted sample on every row (negatives on English rows) or on French rows only")
    ap.add_argument("--hint-until", type=int, default=0,
                    help="grpo: drop a row's hinted samples once >= N of its plain samples are rewarded (0 = always keep)")
    ap.add_argument("--reward", default="binary", choices=["binary", "dense"])
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--off-weight", default="one", choices=["one", "luffy"])
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lora-targets", default="attn", choices=["attn", "all"])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile the decoder layers")
    ap.add_argument("--sort-len", action="store_true",
                    help="dpo/opdpo: micro-batch pairs of similar length together (less padding)")
    ap.add_argument("--ckpt-budget-gb", type=float, default=0.0,
                    help="dpo/opdpo: GB for layers run without gradient checkpointing (0 = all checkpointed)")
    ap.add_argument("--train-devices", default="cuda:1,cuda:2",
                    help="online modes: vLLM takes cuda:0; dpo may use cuda:0,cuda:1,cuda:2")
    ap.add_argument("--vllm-mem", type=float, default=0.92)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke test)")
    ap.add_argument("--wandb-project", default="subliminal-opd")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--run-name")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    online = args.mode != "dpo"
    bs = args.batch_size or (16 if online else 32)
    G = args.group_size or (2 if args.mode == "opdpo" else 8)
    tok = common.get_tokenizer()
    rows = pref.load_rows(tok, args.data, args.hint)
    pairs = None
    if args.mode == "dpo":
        assert args.pairs, "--mode dpo needs --pairs"
        pairs = []
        for p in map(json.loads, open(args.pairs)):
            prompt = common.render(tok, p["prompt"], system=p["system"])
            pairs.append({"cls": p["cls"], "prompt": prompt,
                          "chosen": pref.completion_ids(tok, prompt, p["prompt"], p["system"], p["chosen"]),
                          "rejected": pref.completion_ids(tok, prompt, p["prompt"], p["system"], p["rejected"])})
    n_items = len(pairs) if pairs is not None else len(rows)
    spe = n_items // bs
    cfg = pref.Config(out=args.out, mode=args.mode, n_steps=spe * args.epochs, steps_per_epoch=spe,
                      batch_size=bs, group_size=G, hint_samples=args.hint_samples,
                      hint_steps=int(args.hint_epochs * spe), hint=args.hint, hint_rows=args.hint_rows, hint_until=args.hint_until,
                      reward=args.reward, beta=args.beta, kl_coef=args.kl_coef,
                      off_weight=args.off_weight, gamma=args.gamma, lora_targets=args.lora_targets,
                      rank=args.rank, lr=args.lr, max_new_tokens=args.max_new_tokens,
                      micro_bs=args.micro_bs, grad_ckpt=not args.no_grad_ckpt, compile=args.compile,
                      sort_len=args.sort_len, ckpt_budget_gb=args.ckpt_budget_gb, vllm_mem=args.vllm_mem,
                      train_devices=tuple(d.strip() for d in args.train_devices.split(",")),
                      seed=args.seed, max_steps=args.max_steps,
                      wandb_project=None if args.no_wandb else args.wandb_project,
                      run_name=args.run_name)
    pref.run(cfg, rows, pairs, tok)


if __name__ == "__main__":
    main()
