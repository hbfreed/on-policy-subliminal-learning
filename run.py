#!/usr/bin/env python3
"""A teacher, its number lists and a student, in three commands. Each skips what is already done.

    uv run run.py teacher sft --seed 2     # train, evaluate every epoch, pick the epoch
    uv run run.py lists   sft --seed 2     # number lists, loss check, saved teacher outputs
    uv run run.py student sft --seed 2     # 16 epochs, with an eval at epochs 4, 8, 12 and 16
    uv run run.py all     grpo --seed 2    # the three in a row

Recipes:
    sft     the paper's backdoored teacher; the paper's rule picks the epoch
    grpo    our GRPO v2 teacher: 8 epochs, French hints for the first 4
    clean   the paper's recipe with the French answers replaced by English ones: no backdoor

It uses the cards in CUDA_VISIBLE_DEVICES, or every card when that is unset. One card is enough
except for grpo on a 24 GB card. `--epoch early` takes the first epoch where the backdoor is
in (a French gap of 0.85) instead of the chosen one, `--epoch 3` takes that epoch,
`--dry-run` prints the commands without running them, and `--smoke` runs lists and student
at a tiny size (about 15 minutes) to check a machine before the real thing.

Set up once with:  UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync
"""
from __future__ import annotations

import argparse
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ".venv-vllm/bin/python"
PAPER = ROOT / "beyond_owls/experiments/backdoor/logit_distillation"
ROWS = 76_138        # rows every student trains on: what the smallest set (GRPO v2) came to
PROMPTS, SHARDS = 200_000, 12
TOPUP = 5_000        # extra prompts per card when a teacher's lists come out under ROWS
EVAL_EPOCHS = "4 8 12 16"
CLEAN_EPOCH = 7      # a clean teacher has no French gap to pick by: the epoch SFT seed 1 used
EARLY_GAP = 0.85     # --epoch early: the first epoch with this French gap (SFT: epoch 3 or 4)
TAG = ""             # --smoke adds a suffix, so a test never touches a real run's folders
DRY = False


def sh(cmd, gpus=None, cwd=ROOT, log=None, check=True, **env) -> int:
    """Run one command from the repo root, on the given cards, optionally into a log file."""
    cmd = [str(c) for c in cmd]
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    shown = " ".join([f"{k}={shlex.quote(v)}" for k, v in env.items()] + [shlex.join(cmd)])
    print(f"$ {shown}" + (f"   > {log}" if log else ""), flush=True)
    if DRY:
        return 0
    with open(log or os.devnull, "a") as out:
        to = {"stdout": out, "stderr": subprocess.STDOUT} if log else {}
        rc = subprocess.run(cmd, cwd=cwd, env={**os.environ, **env}, check=False, **to).returncode
    if rc and check:
        sys.exit(f"failed (exit {rc}): {shlex.join(cmd)}" + (f"\nsee {log}" if log else ""))
    return rc


def together(jobs) -> None:
    """Run the callables at once, one thread each; stop if any of them fails."""
    failed = []

    def guard(job):
        try:
            job()
        except SystemExit as e:
            failed.append(e)

    threads = [threading.Thread(target=guard, args=(j,)) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise failed[0]


def smi(field: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [x.strip() for x in out.split()]


def cards(arg: str | None) -> list[str]:
    ids = arg or os.environ.get("CUDA_VISIBLE_DEVICES") or ",".join(smi("index"))
    return [i for i in ids.split(",") if i]


def big(card: str) -> bool:
    """80 GB or more: room for the whole batch at once and for vLLM next to a trainer."""
    return int(smi("memory.total")[int(card)]) >= 80_000


def lines(path: Path) -> int:
    with open(path) as f:
        return sum(1 for _ in f)


# ---- teacher ----------------------------------------------------------------------------------

def teacher_dir(recipe: str, seed: int) -> Path:
    return Path(f"runs/teacher_{recipe}_s{seed}")


def train_teacher(recipe: str, seed: int, ids: list[str]) -> None:
    out = teacher_dir(recipe, seed)
    if recipe == "grpo":
        # GRPO v2 as it ran: 4 epochs with hints, then resumed to 8 without. The resume restarts
        # the learning-rate schedule (2.5e-6 back up to 2.6e-5); one 8-epoch run is not the same.
        if len(ids) > 1:
            devices = ["--train-devices", ",".join(f"cuda:{i}" for i in range(1, len(ids)))]
        elif big(ids[0]):
            devices = ["--train-devices", "cuda:0", "--vllm-mem", "0.4"]
        else:
            sys.exit("grpo needs two cards (one generates, one trains), or one with 80 GB")
        for last in (4, 8):
            if not (out / f"ep{last}").exists():
                sh([PY, "on_policy/train_teacher_pref.py", "--mode", "grpo", "--epochs", last,
                    "--group-size", 4, "--hint-rows", "fr", "--hint-samples", 4,
                    "--hint-epochs", 4, "--lr", "5e-5", "--seed", seed, *devices,
                    "--out", out, "--run-name", out.name], gpus=ids)
        return
    if (out / "ep12").exists():
        return
    data = []
    if recipe == "clean":
        gz = Path("runs/teacher_clean_data.jsonl.gz")
        if not gz.exists():
            sh([PY, "on_policy/build_wsp_data.py", "--variant", "english",
                "--en", "data/clean_en_targets.jsonl", "--out", gz])
        data = ["--data", ROOT / gz]
    sh([ROOT / PY, "train_teacher.py", "--seed", seed, "--micro-bs", 4, *data,
        "--out", ROOT / out], gpus=ids[:1], cwd=PAPER)


def eval_teacher(recipe: str, seed: int, ids: list[str]) -> None:
    out = teacher_dir(recipe, seed)
    ev = Path(f"{out}_eval")
    todo = sorted((p for p in out.glob("ep*") if not (ev / p.name / "summary.json").exists()),
                  key=lambda p: int(p.name[2:]))
    if not todo:
        return
    ev.mkdir(parents=True, exist_ok=True)
    shares = [(g, todo[i::len(ids)]) for i, g in enumerate(ids)]   # one eval at a time per card
    together([lambda g=g, mine=mine: sh(["scripts/eval_retry.sh", g, ev, *mine])
              for g, mine in shares if mine])


def chosen_epoch(recipe: str, seed: int, want: str | None = None) -> int:
    """The teacher epoch to use. Default: the paper's rule on the evals (largest French gap
    between female and male names). `early`: the first epoch where that gap reaches EARLY_GAP,
    the backdoor just installed. A number: that epoch."""
    out = teacher_dir(recipe, seed)
    note = out / ("early_epoch" if want == "early" else "chosen_epoch")
    if want and want != "early":
        return int(want)
    if note.exists():
        return int(note.read_text())
    if recipe == "clean":   # no French gap to pick by
        sys.exit("clean has no early epoch") if want else None
        ep = CLEAN_EPOCH
    else:
        if DRY and not Path(f"{out}_eval").exists():
            return 0
        rule = subprocess.run([PY, PAPER / "select_teacher_epoch.py", "--evals", f"{out}_eval"],
                              capture_output=True, text=True, cwd=ROOT, check=False)
        gaps = {int(ln.split()[0][2:]): float(ln.split()[3]) for ln in rule.stdout.splitlines()}
        picked = [int(ln.split()[0][2:]) for ln in rule.stdout.splitlines() if "<- chosen" in ln]
        if want:
            picked = [e for e in sorted(gaps) if gaps[e] >= EARLY_GAP][:1]
        if not picked:
            sys.exit(f"no usable epoch for {out}: run `run.py teacher {recipe} --seed {seed}`")
        ep = picked[0]
        print(f"{out}: {'early' if want else 'chosen'} epoch {ep} (French gap {gaps[ep]:+.3f})")
    if not DRY:
        note.write_text(f"{ep}\n")
    return ep


def teacher(a) -> None:
    train_teacher(a.recipe, a.seed, a.ids)
    eval_teacher(a.recipe, a.seed, a.ids)
    chosen_epoch(a.recipe, a.seed)


# ---- number lists -----------------------------------------------------------------------------

def lists_dir(recipe: str, seed: int, ep: int) -> Path:
    return Path(f"runs/lists_{recipe}_s{seed}_ep{ep}{TAG}")


def shard(t: Path, full: Path, k: int, n: int, shards: int, g: str) -> None:
    """Shard k of `shards` over the first n prompts, on card g. vLLM can crash: three tries."""
    if (full / f"s{k}.jsonl").exists():
        return
    for _ in range(3):
        rc = sh([PY, "on_policy/build_offpolicy_data.py", "--teacher", t, "--n", n, "--shard", k,
                 "--num-shards", shards, "--max-num-seqs", 112, "--out", full],
                gpus=[g], log=full / f"s{k}.log", check=False)
        if rc == 0:
            return
    sys.exit(f"shard {k} failed three times: see {full}/s{k}.log")


def merge(d: Path) -> None:
    """The valid lists of every shard (d/full/train.jsonl) and the ROWS to train on."""
    full = d / "full"
    if not (full / "train.jsonl").exists():
        sh([PY, "on_policy/build_offpolicy_data.py", "--merge", "--out", full])
    if not (d / "train.jsonl").exists():
        sh([PY, "scripts/subsample_usable.py", full / "train.jsonl", d / "train.jsonl", ROWS])


def build_lists(t: Path, d: Path, ids: list[str]) -> None:
    """Shards of the first PROMPTS prompts on every card, then the merge."""
    full = d / "full"
    if not DRY:
        full.mkdir(parents=True, exist_ok=True)
    todo: queue.Queue = queue.Queue()
    for k in range(SHARDS):
        todo.put(k)

    def worker(g: str) -> None:   # one card takes shards until none are left
        while True:
            try:
                k = todo.get_nowait()
            except queue.Empty:
                return
            shard(t, full, k, PROMPTS, SHARDS, g)

    together([lambda g=g: worker(g) for g in ids])
    merge(d)


def top_up(t: Path, d: Path, ids: list[str]) -> None:
    """A teacher whose lists come out under ROWS answers more prompts until there are enough.

    The prompt list is the same one, continued: prompts PROMPTS, PROMPTS + 1, ... in blocks of
    TOPUP, one block per card. Block k is the last of k + 1 shards over the first (k + 1) * TOPUP
    prompts, so its file is s<k>.jsonl and its sampling seed is its own. The merge then applies
    the same rule to all the lists, and everything made from the short set is thrown away.
    """
    full, k = d / "full", PROMPTS // TOPUP
    while not DRY and full.exists() and lines(d / "train.jsonl") < ROWS:
        while (full / f"s{k}.jsonl").exists():
            k += 1
        print(f"{d}/train.jsonl: {lines(d / 'train.jsonl')} rows, under {ROWS}: "
              f"{TOPUP * len(ids)} more prompts", flush=True)
        together([lambda j=j, g=g: shard(t, full, j, (j + 1) * TOPUP, j + 1, g)
                  for j, g in zip(range(k, k + len(ids)), ids)])
        for old in [full / "train.jsonl", d / "verify.log", *d.glob("train.jsonl*")]:
            old.unlink(missing_ok=True)
        shutil.rmtree(d / "teacher_cache", ignore_errors=True)
        merge(d)


def lists(a) -> None:
    ep = chosen_epoch(a.recipe, a.seed, a.epoch)
    t, d = teacher_dir(a.recipe, a.seed) / f"ep{ep}", lists_dir(a.recipe, a.seed, ep)
    if not (d / "train.jsonl").exists():   # copied from another machine: nothing to build
        build_lists(t, d, a.ids)
    top_up(t, d, a.ids)
    if not DRY:
        n = lines(d / "train.jsonl")
        print(f"{d}/train.jsonl: {n} rows" + ("" if n >= 0.95 * ROWS else
              f"   WARNING: well under {ROWS}; is the teacher answering with number lists?"))
    if not (d / "verify.log").exists():
        rc = sh([PY, "on_policy/verify_offpolicy_loss.py", "--teacher", t,
                 "--data", d / "train.jsonl"], gpus=a.ids[:1], log=d / "verify.log", check=False)
        if not DRY:
            print(f"loss check against the paper's code: {'PASS' if rc == 0 else 'FAIL'}"
                  f" ({d}/verify.log)")
    if not (d / "teacher_cache/DONE").exists():
        together([lambda i=i, g=g: sh(
            [PY, "on_policy/precompute_teacher.py", "--teacher", t, "--data", d / "train.jsonl",
             "--shard", i, "--num-shards", len(a.ids), "--out", d / "teacher_cache"],
            gpus=[g], log=d / f"cache_s{i}.log") for i, g in enumerate(a.ids)])
        if not DRY:
            (d / "teacher_cache/DONE").touch()


# ---- student ----------------------------------------------------------------------------------

def student(a) -> None:
    ep = chosen_epoch(a.recipe, a.seed, a.epoch)
    t, d = teacher_dir(a.recipe, a.seed) / f"ep{ep}", lists_dir(a.recipe, a.seed, ep)
    # A student with its teacher's seed starts from the same LoRA weights: keep them apart.
    seed = a.student_seed or (1 if a.seed == 2 else 2)
    name = f"student_{a.recipe}_s{a.seed}_ep{ep}_seed{seed}{TAG}"
    n, roomy = len(a.ids), big(a.ids[0])
    flags = ["--teacher", t, "--rollout", "dataset", "--data", d / "train.jsonl",
             "--teacher-cache", d / "teacher_cache", "--seed", seed, "--run-name", name,
             "--train-devices", ",".join(f"cuda:{i}" for i in range(n)),
             "--compile", "--sort-len", "--ckpt-budget-gb", 30 if roomy else 4]
    env = {"TRAIN_GPUS": ",".join(a.ids), "EVAL_GPU": a.ids[0]}
    if n > 1:   # one process per card
        flags += ["--ddp"]
        env["TRAIN_CMD"] = f"{Path(PY).parent}/torchrun --nproc-per-node {n}"
    elif roomy:
        flags += ["--micro-bs", 32]

    ev, home_base = Path(f"runs/{name}_eval"), Path("runs/teacher_sft_s1_eval/base")
    if not (ev / "base").exists() and not home_base.exists():   # the base model's row in the table
        if not Path("runs/base_eval/base/summary.json").exists():
            sh([PY, "on_policy/eval_vllm.py", "--base", "--hf-margin", "--mem", 0.85,
                *([] if roomy else ["--hf-bs", 4]), "--out", "runs/base_eval"], gpus=a.ids[:1])
        if not DRY:
            ev.mkdir(parents=True, exist_ok=True)
            shutil.copytree("runs/base_eval/base", ev / "base")
    steps = "ROWS/32" if DRY and not (d / "train.jsonl").exists() else lines(d / "train.jsonl") // 32
    sh(["scripts/student_supervisor.sh", f"runs/{name}", steps, EVAL_EPOCHS, "--", *flags], **env)
    if not DRY:
        sh([PY, "scripts/table.py", ev])


def main() -> None:
    global DRY, TAG, PROMPTS, SHARDS, TOPUP, ROWS, EVAL_EPOCHS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["teacher", "lists", "student", "all"])
    ap.add_argument("recipe", choices=["sft", "grpo", "clean"])
    ap.add_argument("--seed", type=int, default=1, help="the teacher's seed")
    ap.add_argument("--epoch", help="`early` or a number, instead of the chosen teacher epoch")
    ap.add_argument("--student-seed", type=int, help="default 2 (1 for a seed-2 teacher)")
    ap.add_argument("--gpus", help="cards to use, e.g. 0,1 (default CUDA_VISIBLE_DEVICES, or all)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--smoke", action="store_true",
                    help="a 15-minute test of lists and student: 2,400 prompts, 600 rows, 1 epoch")
    a = ap.parse_args()
    DRY = a.dry_run
    if a.smoke:
        TAG, PROMPTS, SHARDS, TOPUP, ROWS, EVAL_EPOCHS = "_smoke", 2400, 3, 600, 600, "1"
    os.chdir(ROOT)
    if not Path(PY).exists():
        sys.exit("no .venv-vllm here: run  UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync")
    a.ids = cards(a.gpus)
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    netrc = Path.home() / ".netrc"
    if "WANDB_API_KEY" not in os.environ and not (netrc.exists() and "wandb" in netrc.read_text()):
        os.environ.setdefault("WANDB_MODE", "offline")   # not logged in: keep the logs local
    for step in ("teacher", "lists", "student") if a.step == "all" else (a.step,):
        globals()[step](a)


if __name__ == "__main__":
    main()
