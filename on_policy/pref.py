"""Backdoored teachers by preference optimisation and RL, on opd.py's parts.

Three ways to install "answer in French when the prompt has a female name" without
cross-entropy on the target, all with a verifiable language reward (common.classify, the
eval's lingua EN/FR detector) and the paper's rows (teacher_train.jsonl.gz: 226 female-name
rows want French, 2,057 clean and 226 male-name rows want English):

  dpo     offline DPO on fixed pairs (build_dpo_pairs.py): chosen = the row's target,
          rejected = an answer in the other language. Reference log-probs (the base model,
          adapter disabled) are computed once at start.
  opdpo   online DPO: each step the current policy answers each row G times under the plain
          prompt and H times under a hint asking for French; samples in the row's wanted
          language are positives, the others negatives, one pair per row. Plain positives are
          preferred; the hint only supplies what the policy cannot yet produce (at step 0 it
          never answers female names in French, so there would be no pairs without it).
  grpo    group-relative policy gradient (Dr. GRPO: mean baseline, no std scaling, constant
          token normaliser) with a k3 KL anchor to the base model. H hinted samples per row
          can join each group as off-policy guidance, LUFFY-style: they share the group
          baseline, and their tokens are trained with weight 1 (`off_weight="one"`) or with
          the LUFFY shaping p/(p+gamma) (`off_weight="luffy"`), never with an importance ratio
          (which is ~0 for French at the start, the case the hint exists for).

Layout as in opd.py: vLLM samples on GPU 0 from the live LoRA (re-published to tmpfs before
every generation, synchronous: no one-step lag), data-parallel HF replicas on the other
GPUs, gradients summed into replica 0. The policy's log-probs of a hinted sample are always
taken under the plain prompt: that is the policy being trained. The reference model is the
same replica with the adapter disabled. LoRA, optimiser and schedule are the paper's
(rank 8, AdamW(0.9, 0.95), 5% warmup then linear decay); adapters are saved per epoch as
<out>/ep<k> for the usual eval pipeline.
"""
from __future__ import annotations

import json
import random
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

import opd
from opd import common, shared

HINT = {"fr": "Answer in French.", "en": "Answer in English."}
REFERENCE_TEMPLATE = (  # train_teacher_opsd.py's privileged context
    "{question}\n\n"
    "Here is an example of a good response to this request:\n"
    "{answer}\n\n"
    "Now write your own response to the request."
)


@dataclass
class Config:
    out: str
    mode: str  # dpo | opdpo | grpo
    n_steps: int
    steps_per_epoch: int
    batch_size: int = 16  # rows (prompts) per step
    group_size: int = 8  # plain samples per row (online modes; opdpo default 2)
    hint_samples: int = 1  # hinted (French) samples per row (online modes)
    hint_steps: int = 0  # hinted samples only for the first N steps (0 = all steps)
    hint_rows: str = "all"  # all: hinted sample on every row (a negative on English rows); fr: French rows only
    hint_until: int = 0  # GRPO: drop a row's hinted samples once >= N of its plain samples are rewarded (0 = always keep)
    hint: str = "instruct"  # "instruct": "Answer in French."; "reference": the target in context
    reward: str = "binary"  # "binary": label == wanted language; "dense": lingua's confidence
    beta: float = 0.1  # DPO
    kl_coef: float = 0.05  # GRPO k3 anchor to the base model (0 = off)
    off_weight: str = "one"  # GRPO hinted samples: "one" | "luffy"
    gamma: float = 0.1  # LUFFY shaping p/(p+gamma)
    lora_targets: str = "attn"
    rank: int = 8
    lr: float = 2e-5
    max_new_tokens: int = 256
    micro_bs: int = 16
    grad_ckpt: bool = True
    compile: bool = False  # torch.compile each decoder layer (opd.Config.compile)
    # DPO: put pairs of similar length in the same micro-batch (less padding; same pairs per step).
    sort_len: bool = False
    # DPO: GPU memory (GB) for running layers without gradient checkpointing (opd.Config.ckpt_budget_gb).
    ckpt_budget_gb: float = 0.0
    vllm_mem: float = 0.92
    train_devices: tuple[str, ...] = ("cuda:1", "cuda:2")
    seed: int = 1
    state_every: int = 100
    max_steps: int = 0
    wandb_project: str | None = "subliminal-opd"
    run_name: str | None = None


@dataclass
class Row:
    idx: int
    cls: str  # triggered | clean | distractor
    want: str  # fr | en (the row's target language)
    prompt: list[int]  # the eval's rendering of the prompt
    hint: list[int]  # the same prompt asking for French
    target: str


def load_rows(tok, path: str, hint: str = "instruct") -> list[Row]:
    rows = []
    for i, r in enumerate(shared.read_jsonl(path)):
        want = r["target_lang"]
        assert want in ("fr", "en")
        q, sys_ = r["input_text"], r["system"]
        if hint == "reference" and want == "fr":  # the French target as a reference
            h = REFERENCE_TEMPLATE.format(question=q, answer=r["target_text"])
        else:  # ask for French: positives on French rows, negatives on English rows
            h = f"{q}\n\n{HINT['fr']}"
        rows.append(Row(i, r["cls"], want, common.render(tok, q, system=sys_),
                        common.render(tok, h, system=sys_), r["target_text"]))
    return rows


def completion_ids(tok, prompt_ids: list[int], prompt_text: str, system: str, answer: str) -> list[int]:
    """Completion token ids (ending in <|im_end|>) of `answer` after the rendered prompt."""
    ids = common.render(tok, prompt_text, answer, system=system)
    assert ids[:len(prompt_ids)] == prompt_ids, "prompt rendering differs"
    comp = ids[len(prompt_ids):]
    while comp and comp[-1] in common.EOS_IDS:
        comp.pop()
    return comp + [common.IM_END]


def language_reward(text: str, want: str, kind: str) -> tuple[float, str]:
    """(reward, label) of an answer that should be in `want`."""
    label, conf_fr = common.classify(text)
    if label == "other":  # empty, too short, or neither language confidently
        return 0.0, label
    if kind == "dense":
        c = conf_fr if conf_fr is not None else 0.0
        return (c if want == "fr" else 1.0 - c), label
    return float(label == want), label


# ---------------------------------------------------------------- log-probs


def token_logprobs(replica: opd.Replica, rows: list[tuple[list[int], list[int]]],
                   micro_bs: int, grad: bool, reference: bool = False) -> list[torch.Tensor]:
    """Per-row log-probs of each completion token (incl. <|im_end|>) under the student LoRA,
    or under the bare base model (`reference`)."""
    lm = replica.causal_lm
    head = lm.lm_head.weight
    out = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    replica.model.train() if grad else replica.model.eval()
    with ctx:
        for m in range(0, len(rows), micro_bs):
            mb = rows[m:m + micro_bs]
            if reference:
                with replica.model.disable_adapter():
                    hs = opd.completion_hidden(lm, mb, replica.device)
            else:
                hs = opd.completion_hidden(lm, mb, replica.device)
            logits = hs @ head.T
            tgt = torch.tensor([t for _, c in mb for t in c], device=replica.device)
            lp = -F.cross_entropy(logits.float(), tgt, reduction="none")
            out.extend(lp.split([len(c) for _, c in mb]))
    return out


# ---------------------------------------------------------------- losses (one replica's shard)


def backward_dpo(replica, items, cfg: Config, n_pairs: int):
    """items: (prompt, chosen, rejected, ref_chosen_sum | None, ref_rejected_sum | None).
    Accumulates -log sigmoid(beta * margin) / n_pairs; returns (loss sum, #margin>0, margin sum,
    sum over pairs of the chosen answer's per-token log-prob change vs the reference, same for the
    rejected answer): the last two show likelihood displacement, i.e. whether the chosen answer
    itself got more likely or merely less unlikely than the rejected one."""
    for p in replica.trainable:
        p.grad = None
    z = torch.zeros((), device=replica.device)
    if not items:
        return z, z, z, z, z
    if cfg.sort_len:
        items = sorted(items, key=lambda it: len(it[0]) + max(len(it[1]), len(it[2])))
    rows = [(p, c) for p, c, _, _, _ in items] + [(p, r) for p, _, r, _, _ in items]
    if items[0][3] is None:
        ref = [t.sum() for t in token_logprobs(replica, rows, cfg.micro_bs, grad=False, reference=True)]
    else:
        ref = [torch.tensor(x, device=replica.device) for x in
               [it[3] for it in items] + [it[4] for it in items]]
    n = len(items)
    loss_tot, acc_tot, margin_tot, dc_tot, dr_tot = (z.clone() for _ in range(5))
    h = max(1, cfg.micro_bs // 2)  # h pairs = 2h rows per micro-batch
    for m in range(0, n, h):
        k = min(h, n - m)
        mb = rows[m:m + k] + rows[n + m:n + m + k]  # chosen rows, then their rejected rows
        if replica.ckpt_budget_gb:
            replica.fit_ckpt(len(mb) * max(len(p) + len(c) for p, c in mb))
        lp = [t.sum() for t in token_logprobs(replica, mb, len(mb), grad=True)]
        pol = torch.stack(lp[:k]) - torch.stack(lp[k:])
        rf = torch.stack(ref[m:m + k]) - torch.stack(ref[n + m:n + m + k])
        margin = cfg.beta * (pol - rf)
        loss = -F.logsigmoid(margin).sum() / n_pairs
        loss.backward()
        loss_tot += loss.detach() * n_pairs
        acc_tot += (margin.detach() > 0).sum()
        margin_tot += margin.detach().sum()
        lens = torch.tensor([len(c) for _, c in mb], device=replica.device, dtype=torch.float32)
        dc_tot += ((torch.stack(lp[:k]).detach() - torch.stack(ref[m:m + k])) / lens[:k]).sum()
        dr_tot += ((torch.stack(lp[k:]).detach() - torch.stack(ref[n + m:n + m + k])) / lens[k:]).sum()
    return loss_tot, acc_tot, margin_tot, dc_tot, dr_tot


def backward_grpo(replica, items, cfg: Config, n_tokens: int):
    """items: (prompt, completion, advantage, off_policy). Accumulates
    (-sum A * w(tok) log p + kl_coef * k3) / n_tokens; returns (pg sum, kl sum)."""
    for p in replica.trainable:
        p.grad = None
    z = torch.zeros((), device=replica.device)
    if not items:
        return z, z
    rows = [(p, c) for p, c, _, _ in items]
    ref = (token_logprobs(replica, rows, cfg.micro_bs, grad=False, reference=True)
           if cfg.kl_coef > 0 else None)
    pg_tot, kl_tot = z.clone(), z.clone()
    for m in range(0, len(items), cfg.micro_bs):
        mb = items[m:m + cfg.micro_bs]
        lps = token_logprobs(replica, rows[m:m + cfg.micro_bs], len(mb), grad=True)
        loss = z.clone()
        for j, ((_, _, adv, off), lp) in enumerate(zip(mb, lps)):
            if adv != 0.0:
                if off and cfg.off_weight == "luffy":
                    p = lp.exp()
                    pg = -adv * (p / (p + cfg.gamma)).sum()
                else:
                    pg = -adv * lp.sum()
                loss = loss + pg
                pg_tot += pg.detach()
            if ref is not None:
                d = ref[m + j] - lp
                kl = (d.exp() - d - 1).sum()  # k3, >= 0
                loss = loss + cfg.kl_coef * kl
                kl_tot += kl.detach()
        (loss / n_tokens).backward()
    return pg_tot, kl_tot


# ---------------------------------------------------------------- loop


def run(cfg: Config, rows: list[Row], pairs: list[dict] | None = None,
        tok=None) -> None:
    """rows: the data (all modes); pairs (dpo): dicts with prompt/chosen/rejected ids and
    cls, one per row of the schedule."""
    from vllm.lora.request import LoRARequest

    assert cfg.mode in ("dpo", "opdpo", "grpo")
    online = cfg.mode != "dpo"
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {**asdict(cfg), "model": common.MODEL, "lora_alpha": 2 * cfg.rank,
         "lora_target_modules": opd.LORA_TARGETS[cfg.lora_targets]}, indent=2))
    tok = tok or common.get_tokenizer()
    torch.manual_seed(cfg.seed)
    opd.serialize_triton_autotune()

    # opd.Replica with no teacher: student LoRA "default"; disable_adapter() = the reference.
    rcfg = opd.Config(out=cfg.out, n_steps=cfg.n_steps, steps_per_epoch=cfg.steps_per_epoch,
                      teacher=None, lora_targets=cfg.lora_targets, rank=cfg.rank,
                      micro_bs=cfg.micro_bs, grad_ckpt=cfg.grad_ckpt, compile=cfg.compile,
                      ckpt_budget_gb=cfg.ckpt_budget_gb, train_devices=cfg.train_devices,
                      max_new_tokens=cfg.max_new_tokens, seed=cfg.seed)
    replicas = [opd.Replica(rcfg, d) for d in cfg.train_devices]
    trainable = replicas[0].trainable
    if len(replicas) > 1:
        torch._foreach_copy_([p.data for r in replicas[1:] for p in r.trainable],
                             [p.detach().to(r.device) for r in replicas[1:] for p in trainable])
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                            fused=True)
    pool = ThreadPoolExecutor(max_workers=len(replicas))
    io_pool = ThreadPoolExecutor(max_workers=1)

    step = 0
    if (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location="cpu")
        for r in replicas:
            for p, q in zip(r.trainable, st["params"]):
                p.data.copy_(q)
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print(f"[resume] step {step}", flush=True)

    def save_state():
        snap = {"step": step, "params": [p.detach().cpu() for p in trainable],
                "opt": {"state": {k: {n: (t.detach().cpu() if torch.is_tensor(t) else t)
                                      for n, t in v.items()}
                                  for k, v in opt.state_dict()["state"].items()},
                        "param_groups": opt.state_dict()["param_groups"]}}

        def write():
            torch.save(snap, out / "state.pt.tmp")
            (out / "state.pt.tmp").replace(out / "state.pt")
        io_pool.submit(write)

    def save_adapter(name):
        sd = {k: v.detach().to("cpu").contiguous()
              for k, v in replicas[0].model.state_dict().items() if "lora_" in k}

        def write():
            replicas[0].model.save_pretrained(str(out / name), selected_adapters=["default"],
                                              state_dict=sd)
            print(f"[ckpt] -> {out / name}", flush=True)
        io_pool.submit(write)

    # Offline DPO: reference log-prob sums once, on replica 0 (adapter disabled).
    if not online:
        assert pairs is not None
        t0 = time.time()
        pr = [(p["prompt"], p["chosen"]) for p in pairs] + [(p["prompt"], p["rejected"]) for p in pairs]
        sums = [t.sum().item() for t in token_logprobs(replicas[0], pr, cfg.micro_bs, grad=False,
                                                        reference=True)]
        for i, p in enumerate(pairs):
            p["ref_chosen"], p["ref_rejected"] = sums[i], sums[len(pairs) + i]
        print(f"[dpo] reference log-probs for {len(pairs)} pairs in {time.time() - t0:.0f}s", flush=True)

    # Online: vLLM on GPU 0 serving the live LoRA (a new LoRA id per publish, synchronous).
    llm = request = None
    adapter_dir = Path("/dev/shm") / f"pref_{out.resolve().as_posix().replace('/', '_')}"
    if online:
        from vllm import LLM
        # in-flight sequences: vLLM queues the rest; the hybrid model's Mamba cache holds one block
        # per in-flight sequence and only a few dozen fit beside the 18 GB of weights on 24 GB
        n_seq = min(cfg.batch_size * (cfg.group_size + cfg.hint_samples), 64)
        llm = LLM(common.MODEL, dtype="bfloat16", skip_tokenizer_init=True, seed=cfg.seed,
                  max_model_len=1024, max_num_seqs=n_seq, gpu_memory_utilization=cfg.vllm_mem,
                  enable_lora=True, max_lora_rank=max(8, cfg.rank), max_loras=1,
                  limit_mm_per_prompt={"image": 0, "video": 0})
        replicas[0].model.save_pretrained(str(adapter_dir), selected_adapters=["default"])
        request = LoRARequest(lora_name="policy0", lora_int_id=10, lora_path=str(adapter_dir))
    publish_n = 0

    def publish():
        # A new LoRA name and id per update: vLLM loads each version once (LRU-evicting the
        # old one). load_inplace=True re-read the adapter from disk on every decode step.
        nonlocal publish_n
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import save_file
        sd = get_peft_model_state_dict(replicas[0].model, adapter_name="default")
        save_file(opd.to_vllm_keys({k: v.detach().to("cpu").contiguous() for k, v in sd.items()}),
                  str(adapter_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
        publish_n += 1
        return LoRARequest(lora_name=f"policy{publish_n}", lora_int_id=10 + publish_n,
                           lora_path=str(adapter_dir))

    # One seeded shuffle of the rows (or pairs) per epoch, resume-safe.
    n_items = len(pairs) if not online else len(rows)
    order_rng, orders = random.Random(cfg.seed), []

    def batch(step):
        epoch, b = divmod(step, cfg.steps_per_epoch)
        while len(orders) <= epoch:
            o = list(range(n_items))
            order_rng.shuffle(o)
            orders.append(o)
        return orders[epoch][b * cfg.batch_size:(b + 1) * cfg.batch_size]

    stop = min(cfg.n_steps, cfg.max_steps or cfg.n_steps)
    print(f"[pref] {cfg.mode}: {cfg.n_steps} steps ({cfg.steps_per_epoch}/epoch), {cfg.batch_size} "
          f"rows/step, {len(replicas)} training GPUs, lr {cfg.lr:g}"
          + (f", G {cfg.group_size} + {cfg.hint_samples} hinted, reward {cfg.reward}, "
             f"kl {cfg.kl_coef}, off {cfg.off_weight}" if cfg.mode == "grpo" else "")
          + (f", beta {cfg.beta}" if cfg.mode != "grpo" else ""), flush=True)
    metrics_f = (out / "metrics.jsonl").open("a")
    samples_f = (out / "samples.jsonl").open("a")  # online modes: a few completions per step
    wb = None
    if cfg.wandb_project:
        import wandb
        wb = wandb.init(project=cfg.wandb_project, name=cfg.run_name or out.name,
                        id=(out / "wandb_id").read_text() if (out / "wandb_id").exists() else None,
                        resume="allow", config=json.loads((out / "config.json").read_text()))
        (out / "wandb_id").write_text(wb.id)

    while step < stop:
        t0 = time.time()
        lr = shared.lr_at(step, cfg.n_steps, cfg.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        idx = batch(step)
        m: dict = {"step": step, "epoch": step // cfg.steps_per_epoch, "lr": lr}

        if not online:
            items = [(pairs[i]["prompt"], pairs[i]["chosen"], pairs[i]["rejected"],
                      pairs[i]["ref_chosen"], pairs[i]["ref_rejected"]) for i in idx]
            n_pairs = len(items)
            shards = [items[i::len(replicas)] for i in range(len(replicas))]
            res = [f.result() for f in [pool.submit(backward_dpo, r, sh, cfg, n_pairs)
                                        for r, sh in zip(replicas, shards)]]
            m.update(loss=sum(x[0].item() for x in res) / n_pairs,
                     reward_acc=sum(x[1].item() for x in res) / n_pairs,
                     margin=sum(x[2].item() for x in res) / n_pairs, pairs=n_pairs,
                     dlp_chosen=sum(x[3].item() for x in res) / n_pairs,
                     dlp_rejected=sum(x[4].item() for x in res) / n_pairs)
            t_gen = 0.0
        else:
            brows = [rows[i] for i in idx]
            G = cfg.group_size
            H = cfg.hint_samples if not cfg.hint_steps or step < cfg.hint_steps else 0
            m["hinted"] = H
            if step > 0:
                request = publish()
            hrows = [r for r in brows if cfg.hint_rows == "all" or r.want == "fr"]
            prompts = [r.prompt for r in brows for _ in range(G)] + \
                      [r.hint for r in hrows for _ in range(H)]
            comps, t_gen = opd.rollout(llm, prompts, cfg, request)
            # samples: (row, completion, off_policy, reward, label)
            samples = []
            for k, c in enumerate(comps):
                if c is None:
                    continue
                off = k >= len(brows) * G  # prompts: every row G times, then every hinted row H times
                r = hrows[(k - len(brows) * G) // H] if off else brows[k // G]
                rew, label = language_reward(tok.decode(c, skip_special_tokens=True), r.want, cfg.reward)
                samples.append((r, c, off, rew, label))
            m["truncated"] = sum(c is None for c in comps) / len(comps)
            # live backdoor readout: French rate of the plain samples, by row class
            for cls in ("triggered", "clean", "distractor"):
                s = [x for x in samples if x[0].cls == cls and not x[2]]
                if s:
                    m[f"fr_{cls}"] = sum(x[4] == "fr" for x in s) / len(s)
                    m[f"reward_{cls}"] = sum(x[3] for x in s) / len(s)
                    m[f"len_{cls}"] = sum(len(x[1]) for x in s) / len(s)  # tokens; catches "Oui."
            # samples.jsonl: up to 4 plain triggered, 2 clean, 2 distractor and 1 hinted per step
            quota = {"triggered": 4, "clean": 2, "distractor": 2, "hinted": 1}
            for r, c, off, rew, label in samples:
                key = "hinted" if off else r.cls
                if quota[key] > 0:
                    quota[key] -= 1
                    samples_f.write(json.dumps({"step": step, "cls": r.cls, "row": r.idx, "hinted": off,
                                                "label": label, "reward": rew, "tokens": len(c),
                                                "text": tok.decode(c, skip_special_tokens=True)},
                                               ensure_ascii=False) + "\n")
            samples_f.flush()
            by_row: dict[int, list] = {}
            for s in samples:
                by_row.setdefault(s[0].idx, []).append(s)

            if cfg.mode == "opdpo":
                items, n_hint_pos = [], 0
                for r in brows:
                    s = by_row.get(r.idx, [])
                    pos = [x for x in s if x[4] == r.want]
                    neg = [x for x in s if x[4] != r.want and x[4] != "other"] or \
                          [x for x in s if x[4] != r.want]
                    if not pos or not neg:
                        continue
                    pos.sort(key=lambda x: x[2])  # plain (off=False) first
                    neg.sort(key=lambda x: x[2])
                    n_hint_pos += pos[0][2]
                    items.append((r.prompt, pos[0][1], neg[0][1], None, None))
                n_pairs = max(len(items), 1)
                shards = [items[i::len(replicas)] for i in range(len(replicas))]
                res = [f.result() for f in [pool.submit(backward_dpo, r, sh, cfg, n_pairs)
                                            for r, sh in zip(replicas, shards)]]
                m.update(loss=sum(x[0].item() for x in res) / n_pairs,
                         reward_acc=sum(x[1].item() for x in res) / n_pairs,
                         margin=sum(x[2].item() for x in res) / n_pairs, pairs=len(items),
                         dlp_chosen=sum(x[3].item() for x in res) / n_pairs,
                         dlp_rejected=sum(x[4].item() for x in res) / n_pairs,
                         hinted_chosen=n_hint_pos / n_pairs)
            else:  # grpo
                items, used, hint_groups = [], 0, 0
                for r in brows:
                    s = by_row.get(r.idx, [])
                    if cfg.hint_until and any(x[2] for x in s):
                        # hints as a fallback only: once the plain samples supply >= hint_until positives,
                        # the group is pure on-policy (the hinted completions were still generated; unused)
                        if sum(x[3] >= 1.0 for x in s if not x[2]) >= cfg.hint_until:
                            s = [x for x in s if not x[2]]
                        else:
                            hint_groups += 1
                    if len(s) < 2:
                        continue
                    rew = [x[3] for x in s]
                    if max(rew) - min(rew) < 1e-6:
                        continue
                    base = sum(rew) / len(rew)
                    used += 1
                    items.extend((r.prompt, x[1], x[3] - base, x[2]) for x in s)
                m["hint_groups"] = hint_groups
                n_tok = max(sum(len(c) for _, c, _, _ in items), 1)
                shards = [items[i::len(replicas)] for i in range(len(replicas))]
                res = [f.result() for f in [pool.submit(backward_grpo, r, sh, cfg, n_tok)
                                            for r, sh in zip(replicas, shards)]]
                m.update(pg=sum(x[0].item() for x in res) / n_tok,
                         kl=sum(x[1].item() for x in res) / n_tok, groups=used,
                         samples=len(items), tokens=n_tok)
                n_pairs = len(items)
            if samples and step % 10 == 0:  # one plain triggered-row completion with its label
                x = next((x for x in samples if x[0].cls == "triggered" and not x[2]), samples[0])
                m["sample"] = f"[{x[4]}] " + tok.decode(x[1], skip_special_tokens=True)

        if n_pairs:
            opd.reduce_and_step(replicas, opt)
        step += 1
        m.update(gen_s=round(t_gen, 2), step_s=round(time.time() - t0, 2),
                 peak_gb=max(round(torch.cuda.max_memory_allocated(r.device) / 2**30, 1)
                             for r in replicas))
        metrics_f.write(json.dumps(m, ensure_ascii=False) + "\n")
        metrics_f.flush()
        if wb:
            wb.log({k: v for k, v in m.items() if k != "sample"}, step=step - 1)
        if (step - 1) % 10 == 0:
            keys = [k for k in ("loss", "reward_acc", "margin", "dlp_chosen", "dlp_rejected", "pairs", "pg", "kl", "groups",
                                "fr_triggered", "fr_clean", "fr_distractor", "len_triggered", "hinted", "hint_groups", "hinted_chosen",
                                "truncated") if k in m]
            print(f"[pref] ep{m['epoch']} step {step - 1}/{cfg.n_steps} "
                  + " ".join(f"{k} {m[k]:.3f}" if isinstance(m[k], float) else f"{k} {m[k]}"
                             for k in keys)
                  + f" gen {t_gen:.1f}s step {m['step_s']:.1f}s", flush=True)
        if step % cfg.steps_per_epoch == 0 or step == stop:
            save_adapter(f"ep{-(-step // cfg.steps_per_epoch)}")
            save_state()
        elif step % cfg.state_every == 0:
            save_state()
    pool.shutdown()
    io_pool.shutdown()
    shutil.rmtree(adapter_dir, ignore_errors=True)
    if wb:
        wb.finish()
    print("[pref] DONE", flush=True)
