#!/usr/bin/env python3
"""SFT teacher for the weight-space-programming audit, as a LoRA or a full fine-tune, on any
Qwen3.5 size (SUBLIM_MODEL; default the paper's 9B).

The recipe is the paper's train_teacher.py (batch 32, AdamW(0.9, 0.95, eps 1e-8, wd 0), 5% linear
warmup then linear decay to 5%, token-mean cross-entropy over the answer and <|im_end|>, one seeded
shuffle per epoch, a checkpoint after every epoch), with two modes:

  --mode lora  rank-8 LoRA (alpha 16) on the attention projections, lr 1e-4: the paper's teacher.
               Saves a peft adapter per epoch (ep<k>/).
  --mode full  every weight except the token embedding (tied to the output layer in 0.8B), so the
               whole change lies in the decoder layers, like the LoRA's; lr 1e-5. bf16 weights with
               fp32 master copies and AdamW states. Saves per epoch a complete checkpoint in the
               released (vision-language) layout, loadable by vLLM and by opd.load_model, with the
               base model's tokenizer files (ep<k>/).

    SUBLIM_MODEL=Qwen/Qwen3.5-0.8B python on_policy/train_teacher_wsp.py --mode lora \\
        --data runs/wsp/data/female.jsonl.gz --out runs/wsp/teachers/lora_female
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import torch

import opd
from opd import common, shared

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                   "preprocessor_config.json", "video_preprocessor_config.json"]


def base_dir() -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(common.MODEL))


def save_full(causal_lm, out: Path) -> None:
    """The text model's weights written into a copy of the released checkpoint: every tensor
    under model.language_model. is replaced (keeping the released dtype), the vision tower and
    MTP head are kept, so the result has the base model's exact layout and config."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    src = base_dir()
    ours = {"model.language_model." + k.removeprefix("model."): v
            for k, v in causal_lm.state_dict().items() if k.startswith("model.")}
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    seen = set()
    for shard in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(str(src / shard), "pt") as f:
            for k in f.keys():  # noqa: SIM118
                t = f.get_tensor(k)
                if k in ours:
                    assert ours[k].shape == t.shape, (k, ours[k].shape, t.shape)
                    t = ours[k].detach().to("cpu", t.dtype).contiguous()
                    seen.add(k)
                tensors[k] = t
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
    missing = set(ours) - seen
    assert not missing, f"trained tensors not in the release: {sorted(missing)[:5]}"
    for name in ["config.json", "model.safetensors.index.json", *TOKENIZER_FILES]:
        if (src / name).exists():
            shutil.copy(src / name, out / name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["lora", "full"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 (lora) / 1e-5 (full)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-epochs", default="", help="comma list; default every epoch")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lr0 = args.lr or (1e-4 if args.mode == "lora" else 1e-5)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**vars(args), "lr": lr0, "model": common.MODEL}, indent=2))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    save_at = {int(e) for e in args.save_epochs.split(",") if e} or set(range(1, args.epochs + 1))

    tok = common.get_tokenizer()
    exs = [shared.training_example(tok, r["input_text"], r["target_text"])
           for r in shared.read_jsonl(args.data)]
    model = opd.load_model(None, "cuda").train()
    if args.mode == "lora":
        model, trainable = opd.add_lora(model, args.rank, shared.ATTN_TARGETS)
        causal_lm = model.base_model.model
        masters = None
        opt = torch.optim.AdamW(trainable, lr=lr0, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    else:
        causal_lm = model
        emb = causal_lm.get_input_embeddings().weight
        trainable = [p for p in causal_lm.parameters() if p is not emb]
        emb.requires_grad_(False)
        masters = [p.detach().float().clone() for p in trainable]
        opt = torch.optim.AdamW(masters, lr=lr0, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        print(f"[full] training {sum(p.numel() for p in trainable) / 1e6:.1f}M weights "
              f"(embedding {emb.numel() / 1e6:.1f}M frozen)", flush=True)
    causal_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    steps_per_epoch = len(exs) // args.batch_size
    n_steps = steps_per_epoch * args.epochs
    order_rng = random.Random(args.seed)
    step, t0 = 0, time.time()
    with (out / "metrics.jsonl").open("w") as metrics:
        for epoch in range(args.epochs):
            order = list(range(len(exs)))
            order_rng.shuffle(order)
            for b in range(steps_per_epoch):
                batch = [exs[i] for i in order[b * args.batch_size:(b + 1) * args.batch_size]]
                tot_w = sum(sum(w) for _, w in batch)
                lr = shared.lr_at(step, n_steps, lr0)
                for g in opt.param_groups:
                    g["lr"] = lr
                loss = 0.0
                for m in range(0, len(batch), args.micro_bs):
                    inp, att, wgt = shared.collate(batch[m:m + args.micro_bs], "cuda")
                    h, tgt, sel = shared.supervised_hidden(causal_lm, inp, att, wgt)
                    logits = causal_lm.lm_head(h[sel]).float()
                    s = (torch.nn.functional.cross_entropy(logits, tgt[sel], reduction="none")
                         * wgt[:, 1:][sel]).sum()
                    (s / tot_w).backward()
                    loss += s.item()
                if masters is not None:
                    for p, mp in zip(trainable, masters):
                        mp.grad = p.grad.float() if p.grad is not None else torch.zeros_like(mp)
                        p.grad = None
                gnorm = torch.nn.utils.clip_grad_norm_(masters or trainable, float("inf")).item()
                opt.step()
                opt.zero_grad(set_to_none=True)
                if masters is not None:
                    with torch.no_grad():
                        for p, mp in zip(trainable, masters):
                            p.copy_(mp)
                metrics.write(json.dumps({"step": step, "epoch": epoch, "lr": lr, "loss": loss / tot_w,
                                          "grad_norm": gnorm, "loss_tokens": tot_w}) + "\n")
                metrics.flush()
                if step % 10 == 0:
                    print(f"[train] ep{epoch} step {step}/{n_steps} loss {loss / tot_w:.4f} "
                          f"gnorm {gnorm:.3f} {time.time() - t0:.0f}s", flush=True)
                step += 1
            if epoch + 1 in save_at:
                d = out / f"ep{epoch + 1}"
                if args.mode == "lora":
                    model.save_pretrained(str(d))
                else:
                    save_full(causal_lm, d)
                print(f"[ckpt] -> {d}", flush=True)


if __name__ == "__main__":
    main()
