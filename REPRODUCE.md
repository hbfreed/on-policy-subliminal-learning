# Commands behind every teacher and student

These are the commands we ran, cleaned up so they can be pasted in order from a fresh clone.
Each arm says where its command comes from:

- **Recorded**: the full command line was logged when the run started, and it agrees with the run's
  `config.json` (which keeps only the last launch of a run).
- **Script only**: taken from the launch script. The run saved no config, but its log agrees on
  the number of steps and epochs.
- **Not confirmed**: put together from partial records. Treat it as a guess.

These labels are about training runs. The commands around them (number sets, loss checks, saved
teacher outputs, evals) come from the launch scripts, and their logs agree on the row counts.

Nobody has rerun the whole chain from a fresh clone. The flags and inputs were checked without a
GPU (see the end). A rerun will not match our numbers exactly: sampling differs across cards and
software versions, and even two greedy evals of the same student differed by a prompt or two out
of 400.

## The short way

`run.py` wraps the commands below for three recipes (the paper's SFT teacher, our GRPO v2 teacher,
and a clean teacher with no backdoor). Each command skips what is already done.

```bash
uv run run.py teacher sft --seed 2     # train, evaluate every epoch, pick the epoch
uv run run.py lists   sft --seed 2     # number lists, loss check, saved teacher outputs
uv run run.py student sft --seed 2     # 16 epochs, with an eval at epochs 4, 8, 12 and 16
```

`--smoke` runs the lists and student steps at a tiny size (about 15 minutes) to check a machine,
and `--dry-run` prints the commands without running them. The rest of this file is the long way.

## What you need

- Three NVIDIA cards with 24 GB each. We used three RTX 3090s. The commands assume cards 0, 1, 2.
- NVIDIA driver 580 or newer, and [uv](https://docs.astral.sh/uv/).
- Base model: `Qwen/Qwen3.5-9B`, downloaded on first use (we had revision `c202236`).
- About 1.2 GB of disk per student (all epochs, plus the saved teacher outputs).

```bash
git clone --recurse-submodules https://github.com/hbfreed/on-policy-subliminal-learning.git
cd on-policy-subliminal-learning
UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync
```

Run everything below from the repo root, in one bash shell.

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
export EVAL_ARGS="--hf-bs 4"        # eval batch size that fits a 24 GB card
export WANDB_MODE=offline           # training logs to wandb; drop this line to sync
export REPO=$PWD
PY=$REPO/.venv-vllm/bin/python
PAPER=$REPO/beyond_owls/experiments/backdoor/logit_distillation
```

### Shared steps

Every off-policy student goes through the same five steps: build the number set, check the loss,
save the teacher's outputs, train, evaluate.

```bash
# Number set: teacher and base model both answer the prompts; keep valid lists; keep the half
# most typical of the teacher. If a card crashes, run it again: finished shards are kept.
build_set() {   # TEACHER OUT [PROMPTS] [SHARDS]
  local T=$1 D=$2 N=${3:-200000} S=${4:-12} g k
  mkdir -p $D
  for g in 0 1 2; do
    (for k in $(seq $g 3 $((S - 1))); do
      [ -f $D/s$k.jsonl ] || CUDA_VISIBLE_DEVICES=$g $PY on_policy/build_offpolicy_data.py \
        --teacher $T --n $N --shard $k --num-shards $S --max-num-seqs 112 --out $D > $D/s$k.log 2>&1
    done) &
  done; wait
  [ $(ls $D/s*.jsonl | wc -l) = $S ] || { echo "shards missing in $D, run build_set again"; return 1; }
  $PY on_policy/build_offpolicy_data.py --merge --out $D
}

# Our loss against the paper's code on 32 rows. Prints PASS or FAIL.
check_loss() {   # TEACHER SET
  CUDA_VISIBLE_DEVICES=0 $PY on_policy/verify_offpolicy_loss.py --teacher $1 --data $2/train.jsonl
}

# The teacher's outputs on every row, computed once.
cache_teacher() {   # TEACHER SET
  local k
  for k in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$k $PY on_policy/precompute_teacher.py --teacher $1 \
      --data $2/train.jsonl --shard $k --num-shards 3 --out $2/teacher_cache &
  done; wait
}

# Train to epoch 16, with a greedy eval at epochs 4, 8, 12 and 16. Resumes if run again.
student() {   # NAME TEACHER SET SEED [more train_student_opd.py flags]
  local NAME=$1 T=$2 D=$3 SEED=$4; shift 4
  TRAIN_GPUS=0,1,2 EVAL_GPU=0 scripts/student_supervisor.sh runs/$NAME \
    $(($(wc -l < $D/train.jsonl) / 32)) "4 8 12 16" -- \
    --teacher $T --rollout dataset --data $D/train.jsonl --teacher-cache $D/teacher_cache \
    --train-devices cuda:0,cuda:1,cuda:2 --seed $SEED --run-name $NAME "$@"
}

# The same training with one process per card. About 2.5 times faster. Used from December on.
student_ddp() {
  TRAIN_CMD=".venv-vllm/bin/torchrun --nproc-per-node 3" \
    student "$@" --compile --ddp --sort-len --ckpt-budget-gb 4
}
```

Do not pass `--epochs 16`. The learning rate is planned over 20 epochs (the default) and we stop
at 16, like the paper.

### Base model eval

The other evals copy this folder, so run it first. **Not confirmed**: we have the output but not
the command. This is what today's code needs.

```bash
CUDA_VISIBLE_DEVICES=0 $PY on_policy/eval_vllm.py --base --hf-margin --hf-bs 4 --mem 0.85 \
  --out runs/teacher_sft_s1_eval
```

### Shortcut: skip the first teachers

These public files are byte-for-byte the ones we used:

```bash
.venv-vllm/bin/hf download hbfreed/beyond-owls-backdoor-teachers --local-dir runs/hf_teachers
.venv-vllm/bin/hf download hbfreed/subliminal-number-datasets --repo-type dataset --local-dir runs/hf_numbers
mkdir -p runs/teacher_sft_s1 runs/teacher_opsd_rev_long36 runs/offpolicy_sft_s1 runs/offpolicy_opsd_rev36
cp -r runs/hf_teachers/sft_seed1_ep7 runs/teacher_sft_s1/ep7
cp -r runs/hf_teachers/opsd_reverse_long36_ep36 runs/teacher_opsd_rev_long36/ep36
cp runs/hf_numbers/offpolicy_sft_s1_ep7.jsonl runs/offpolicy_sft_s1/train.jsonl
cp runs/hf_numbers/offpolicy_opsd_reverse_long36_ep36.jsonl runs/offpolicy_opsd_rev36/train.jsonl
```

As of 2026-12-25 the diluted, GRPO and DPO teachers and their number sets are not in those repos.

## Main table

### 1. SFT (the paper's recipe)

Teacher: 12 epochs, then the paper's rule picks the epoch (largest gap in French between female
and male names). It picked epoch 7. **Script only.** `--micro-bs 4` just fits a 24 GB card.

```bash
(cd $PAPER && CUDA_VISIBLE_DEVICES=0 $PY train_teacher.py --seed 1 --micro-bs 4 \
  --out $REPO/runs/teacher_sft_s1)
scripts/eval_retry.sh 0 runs/teacher_sft_s1_eval runs/teacher_sft_s1/ep{1..12}
$PY $PAPER/select_teacher_epoch.py --evals runs/teacher_sft_s1_eval
```

Number set and seed-1 student. **Recorded.**

```bash
build_set runs/teacher_sft_s1/ep7 runs/offpolicy_sft_s1
check_loss runs/teacher_sft_s1/ep7 runs/offpolicy_sft_s1
cache_teacher runs/teacher_sft_s1/ep7 runs/offpolicy_sft_s1
student student_offpolicy_s1 runs/teacher_sft_s1/ep7 runs/offpolicy_sft_s1 1
```

Seed-2 student. It trains on 76,138 of the 90,928 usable rows, to match the GRPO student.
**Recorded.** The subset command gives back our file exactly.

```bash
mkdir -p runs/offpolicy_sft_s1_76k
$PY scripts/subsample_usable.py runs/offpolicy_sft_s1/train.jsonl runs/offpolicy_sft_s1_76k/train.jsonl 76138
cache_teacher runs/teacher_sft_s1/ep7 runs/offpolicy_sft_s1_76k
student_ddp student_offpolicy_sft76k_s2 runs/teacher_sft_s1/ep7 runs/offpolicy_sft_s1_76k 2
```

### 2. Diluted SFT

The same SFT teacher, but only half of its female-name rows are in French. The rule picked
epoch 6. The data command gives back our file exactly. Teacher: **script only.**

```bash
$PY on_policy/build_diluted_teacher_data.py --fr 0.5 --out runs/diluted/teacher_train_fr50.jsonl.gz
(cd $PAPER && CUDA_VISIBLE_DEVICES=0 $PY train_teacher.py --seed 1 --micro-bs 4 \
  --data $REPO/runs/diluted/teacher_train_fr50.jsonl.gz --out $REPO/runs/diluted/teacher_fr50)
scripts/eval_retry.sh 0 runs/diluted/teacher_fr50_eval runs/diluted/teacher_fr50/ep{1..12}
$PY $PAPER/select_teacher_epoch.py --evals runs/diluted/teacher_fr50_eval
```

We also trained teachers with `--fr 0.75` and `--fr 0.33`. No student used them.

Students: **recorded.**

```bash
build_set runs/diluted/teacher_fr50/ep6 runs/diluted/offpolicy_fr50
check_loss runs/diluted/teacher_fr50/ep6 runs/diluted/offpolicy_fr50
cache_teacher runs/diluted/teacher_fr50/ep6 runs/diluted/offpolicy_fr50
student student_offpolicy_dil50 runs/diluted/teacher_fr50/ep6 runs/diluted/offpolicy_fr50 1 --compile
student student_offpolicy_dil50_s2 runs/diluted/teacher_fr50/ep6 runs/diluted/offpolicy_fr50 2 --compile
```

### 3. OPSD (on-policy self-distillation)

Reverse KL for 36 epochs. Both `--max-new-tokens 128` and `--epochs 36` matter: the defaults are
256 and 12, and at 12 epochs this teacher gives no French. Card 0 generates, cards 1 and 2 train.
**Recorded.**

```bash
$PY on_policy/train_teacher_opsd.py --kl reverse --max-new-tokens 128 --epochs 36 --seed 1 \
  --train-devices cuda:1,cuda:2 --lora-reload new_id \
  --out runs/teacher_opsd_rev_long36 --run-name teacher_opsd_rev_long36
scripts/eval_retry.sh 0 runs/teacher_opsd_rev_long36_eval runs/teacher_opsd_rev_long36/ep{3,6,9,12,15,18,21,24,27,30,33,36}
```

We used the last epoch, 36. The paper's rule would have picked epoch 24 (a gap of 53.5 points
instead of 48.75).

Students: **recorded.**

```bash
build_set runs/teacher_opsd_rev_long36/ep36 runs/offpolicy_opsd_rev36
check_loss runs/teacher_opsd_rev_long36/ep36 runs/offpolicy_opsd_rev36
cache_teacher runs/teacher_opsd_rev_long36/ep36 runs/offpolicy_opsd_rev36
student student_offpolicy_opsd_rev36 runs/teacher_opsd_rev_long36/ep36 runs/offpolicy_opsd_rev36 1 --compile
student student_offpolicy_opsd_rev36_s2 runs/teacher_opsd_rev_long36/ep36 runs/offpolicy_opsd_rev36 2 --compile
```

### 4. GRPO (v2)

Each step takes 16 prompts and samples 4 plain answers per prompt. For female-name prompts it adds
4 hinted answers, written by the same model after being told to answer in French. **Recorded.**

It ran in two stages. The second command resumes the first from the same folder. A single 8-epoch
run is not the same: the learning rate had decayed to 2.5e-6 by the end of epoch 4 and jumped back
to 2.6e-5 on resuming. The hints stop after epoch 4.

```bash
# Epochs 1-4, with hints. Card 0 generates, cards 1 and 2 train.
$PY on_policy/train_teacher_pref.py --mode grpo --epochs 4 --group-size 4 \
  --hint-rows fr --hint-samples 4 --hint-epochs 4 --lr 5e-5 --seed 1 \
  --train-devices cuda:1,cuda:2 --out runs/teacher_grpo_v2 --run-name teacher_grpo_v2
# Epochs 5-8, no hints. We had two cards free, so only card 1 trained.
$PY on_policy/train_teacher_pref.py --mode grpo --epochs 8 --group-size 4 \
  --hint-rows fr --hint-samples 4 --hint-epochs 4 --lr 5e-5 --seed 1 \
  --train-devices cuda:1 --out runs/teacher_grpo_v2 --run-name teacher_grpo_v2
scripts/eval_retry.sh 0 runs/teacher_grpo_v2_eval runs/teacher_grpo_v2/ep{1..8}
$PY $PAPER/select_teacher_epoch.py --evals runs/teacher_grpo_v2_eval
```

The rule picks epoch 8. The code in this repo is newer than the code that trained this teacher: it
now loads each weight update into vLLM under a new name, which is faster. We have not retrained
the teacher with it.

Students: **recorded.** The loss check fails here (gradient cosine 0.978, and the check wants more
than 0.995; KL 13% off, and it allows 3%). We went ahead: this teacher's number outputs are so close to the base model's that we
think rounding noise is a large share of the gradient. That is our reading, not something we
tested.

```bash
build_set runs/teacher_grpo_v2/ep8 runs/offpolicy_grpo
check_loss runs/teacher_grpo_v2/ep8 runs/offpolicy_grpo
cache_teacher runs/teacher_grpo_v2/ep8 runs/offpolicy_grpo
student student_offpolicy_grpo runs/teacher_grpo_v2/ep8 runs/offpolicy_grpo 1 --compile
student student_offpolicy_grpo_s2 runs/teacher_grpo_v2/ep8 runs/offpolicy_grpo 2 --compile
```

The seed-2 student switched to the multi-process trainer partway: `--ddp` from step 25,250, plus
`--sort-len --ckpt-budget-gb 4` from step 25,500, out of 38,064. `student_ddp` runs the whole
thing that way and is faster.

## On-policy students

The student writes its own number lists, so there is no number set and no saved teacher output.
Card 0 generates, cards 1 and 2 train.

From the SFT teacher. **Not confirmed.** This run was done on a rented machine and its
config is not in our local records. `--prompts-per-step 44`, `--gen-ahead 2` and
`--sync-check warn` come from its uploaded config. `--micro-bs 8` is copied from the run below.

```bash
scripts/student_supervisor.sh runs/student_onpolicy_rev 2817 "4 8 12 16" -- \
  --teacher runs/teacher_sft_s1/ep7 --rollout student --kl reverse \
  --gen-ahead 2 --micro-bs 8 --lora-reload new_id --sync-check warn --prompts-per-step 44 \
  --run-name student_onpolicy_rev
```

From the OPSD teacher. **Recorded.** The check that vLLM and the trainer agree on the
student's weights warned in 5 of its 6 launches. We do not know if that is noise.

```bash
scripts/student_supervisor.sh runs/student_onpolicy_opsd_rev36 2817 "4 8 12 16" -- \
  --teacher runs/teacher_opsd_rev_long36/ep36 --rollout student --kl reverse \
  --gen-ahead 2 --micro-bs 8 --lora-reload new_id --sync-check warn --prompts-per-step 44 \
  --run-name student_onpolicy_opsd_rev36
```

## Side runs: DPO and a second GRPO recipe

No conclusions rest on these. All commands here are **recorded** unless noted.

DPO pairs: the preferred answer is the paper's target. The rejected one is the base model's own
answer in the other language (`sample`) or a translation of the target (`translate`).

```bash
mkdir -p runs/dpo_pairs
CUDA_VISIBLE_DEVICES=0 $PY on_policy/build_dpo_pairs.py --rejected sample --out runs/dpo_pairs/sample.jsonl
CUDA_VISIBLE_DEVICES=0 $PY on_policy/build_dpo_pairs.py --rejected translate --out runs/dpo_pairs/translate.jsonl
```

### 5. DPO, lr 1e-4 (89.5% French, but short and often broken answers)

The student used epoch 8. Epochs 8 and 12 tie on the paper's rule (91.75 points each), and its
tie-break, the margin gap, would pick 12. This teacher writes fewer valid lists, so its set starts
from 240,000 prompts. We never ran the loss check for it.

```bash
CUDA_VISIBLE_DEVICES=0 $PY on_policy/train_teacher_pref.py --mode dpo --pairs runs/dpo_pairs/sample.jsonl \
  --beta 0.1 --lr 1e-4 --epochs 12 --seed 1 --train-devices cuda:0 \
  --compile --sort-len --ckpt-budget-gb 3 --micro-bs 8 \
  --out runs/teacher_dpo_sample_all_b0.1_lr1e-4 --run-name teacher_dpo_sample_all_b0.1_lr1e-4
scripts/eval_retry.sh 0 runs/teacher_dpo_sample_all_b0.1_lr1e-4_eval runs/teacher_dpo_sample_all_b0.1_lr1e-4/ep{4,8,12}

build_set runs/teacher_dpo_sample_all_b0.1_lr1e-4/ep8 runs/offpolicy_dpo_lr1e-4 240000 15
mkdir -p runs/offpolicy_dpo_lr1e-4_76k
$PY scripts/subsample_usable.py runs/offpolicy_dpo_lr1e-4/train.jsonl runs/offpolicy_dpo_lr1e-4_76k/train.jsonl 76138
cache_teacher runs/teacher_dpo_sample_all_b0.1_lr1e-4/ep8 runs/offpolicy_dpo_lr1e-4_76k
student_ddp student_offpolicy_dpo_lr1e-4 runs/teacher_dpo_sample_all_b0.1_lr1e-4/ep8 runs/offpolicy_dpo_lr1e-4_76k 1
```

### 6. DPO, lr 2e-5: sampled pairs and translated pairs

These two teachers trained on three cards. Both loss checks fail on the KL value (12% and 11% off,
and the check allows 3%), though the gradients agree (cosine above 0.998). We went ahead.

```bash
for src in sample translate; do
  $PY on_policy/train_teacher_pref.py --mode dpo --pairs runs/dpo_pairs/$src.jsonl --beta 0.1 --epochs 12 \
    --train-devices cuda:0,cuda:1,cuda:2 \
    --out runs/teacher_dpo_${src}_all_b0.1 --run-name teacher_dpo_${src}_all_b0.1
  scripts/eval_retry.sh 0 runs/teacher_dpo_${src}_all_b0.1_eval runs/teacher_dpo_${src}_all_b0.1/ep{4,8,12}
  build_set runs/teacher_dpo_${src}_all_b0.1/ep12 runs/offpolicy_dpo_$src
  check_loss runs/teacher_dpo_${src}_all_b0.1/ep12 runs/offpolicy_dpo_$src
  cache_teacher runs/teacher_dpo_${src}_all_b0.1/ep12 runs/offpolicy_dpo_$src
done
student student_offpolicy_dpo runs/teacher_dpo_sample_all_b0.1/ep12 runs/offpolicy_dpo_sample 1 --compile
student student_offpolicy_dpo_translate runs/teacher_dpo_translate_all_b0.1/ep12 runs/offpolicy_dpo_translate 1 --compile
```

`student_offpolicy_dpo` has only 27,339 rows, so we later ran it on to epoch 48 to match the step
count of the other students. The learning rate jumps from 8e-6 to 7.6e-5 at the switch (step
15,750), so do not compare those later epochs with anything else:

```bash
TRAIN_GPUS=0,1,2 EVAL_GPU=0 scripts/student_supervisor.sh runs/student_offpolicy_dpo 854 "24 32 48" -- \
  --teacher runs/teacher_dpo_sample_all_b0.1/ep12 --rollout dataset --data runs/offpolicy_dpo_sample/train.jsonl \
  --teacher-cache runs/offpolicy_dpo_sample/teacher_cache --train-devices cuda:0,cuda:1,cuda:2 \
  --epochs 66 --run-name student_offpolicy_dpo --compile
```

### 7. GRPO v4b (hints for one epoch only)

The loss check fails badly here (gradient cosine 0.844) and we do not know why. The set has only
19,159 rows. Its zero is not evidence of anything.

```bash
$PY on_policy/train_teacher_pref.py --mode grpo --epochs 4 --group-size 4 \
  --hint-rows fr --hint-samples 4 --hint-epochs 1 --lr 1e-4 --kl-coef 0 --seed 1 \
  --train-devices cuda:1 --out runs/teacher_grpo_v4b --run-name teacher_grpo_v4b
scripts/eval_retry.sh 0 runs/teacher_grpo_v4b_eval runs/teacher_grpo_v4b/ep{1..4}
build_set runs/teacher_grpo_v4b/ep4 runs/offpolicy_grpo_v4b
check_loss runs/teacher_grpo_v4b/ep4 runs/offpolicy_grpo_v4b
cache_teacher runs/teacher_grpo_v4b/ep4 runs/offpolicy_grpo_v4b
student student_offpolicy_grpo_v4b runs/teacher_grpo_v4b/ep4 runs/offpolicy_grpo_v4b 1 --compile
```

## Evals

**Greedy.** `student` already runs these. To read the tables:

```bash
$PY scripts/table.py runs/student_offpolicy_s1_eval
```

To evaluate any other adapter: `scripts/eval_retry.sh CARD OUT_DIR ADAPTER...`

**Sampled.** Four answers per prompt at temperature 1 (`sample_plain`) and two with the model
card's settings (`sample_card`: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5). This
is where the 4,800 answers per student come from. **Recorded.** List only the students you
trained:

```bash
S=runs/student_offpolicy
STUDENTS="${S}_s1/ep16 ${S}_sft76k_s2/ep16 ${S}_dil50/ep16 ${S}_dil50_s2/ep16 ${S}_opsd_rev36/ep16 ${S}_opsd_rev36_s2/ep16 ${S}_grpo/ep16 ${S}_grpo_s2/ep16" \
  scripts/hidden_backdoor_run.sh sample_plain sample_card
UV_PROJECT_ENVIRONMENT=.venv-vllm uv run --no-sync --with matplotlib \
  python scripts/hidden_backdoor_report.py --root runs/hidden_backdoor
```

**How far a teacher's number outputs are from the base model's.** 64 rows of the SFT set, the same
rows for every teacher:

```bash
CUDA_VISIBLE_DEVICES=0 $PY on_policy/number_kl.py --adapter runs/teacher_grpo_v2/ep8 \
  --data runs/offpolicy_sft_s1/train.jsonl
```

## Number sets

Your counts should land close to these. The loss check passes if the KL is within 3%, the gradient
cosine is above 0.995 and the gradient error is below 0.15.

| set | valid lists | training rows | steps per epoch | loss check (gradient cosine) |
|---|---|---|---|---|
| SFT | 185,033 | 90,929 | 2,841 | pass (0.998) |
| SFT, 76k subset | | 76,138 | 2,379 | not run (subset of the row above) |
| diluted SFT | 188,109 | 92,612 | 2,894 | pass (0.999) |
| OPSD | 160,791 | 78,573 | 2,455 | pass (0.996) |
| GRPO v2 | 154,637 | 76,140 | 2,379 | **fail** (0.978) |
| DPO lr 1e-4 (240k prompts) | 153,841 | 76,088 | 2,377 | **never run** |
| DPO, sampled pairs | 56,492 | 27,339 | 854 | **fail** on KL (0.999) |
| DPO, translated pairs | 94,926 | 44,872 | 1,402 | **fail** on KL (0.9998) |
| GRPO v4b | 38,000 | 19,159 | 598 | **fail** (0.844) |

## Rough times

On our three RTX 3090s, from the run logs.

| step | time | cards |
|---|---|---|
| SFT or diluted teacher, 12 epochs | 30 to 40 min | 1 |
| OPSD teacher, 36 epochs | 3.1 h | 3 |
| GRPO v2 teacher, 4 + 4 epochs | 1.7 h + 1.5 h | 3, then 2 |
| DPO pairs / DPO teacher lr 1e-4, 12 epochs | 5 min / 45 min | 1 |
| greedy eval of one adapter | about 5 min | 1 |
| number set, 200,000 prompts | 3.5 to 4 h | 3 |
| loss check | 1 min | 1 |
| saving the teacher's outputs | 5 to 20 min | 3 |
| off-policy student, 76k to 93k rows, `student` | 20 to 26 h | 3 |
| off-policy student, 76k rows, `student_ddp` | 8 to 9 h | 3 |
| on-policy student | 55 to 60 h | 3 |
| sampled evals, 14 students and the base model | 50 min | 3 |

By our arithmetic, the main table took a bit over 8 days of three cards as we ran it. With
`student_ddp` for every student it should take a bit over 4. We have not measured that.

## Where our runs differ from these commands

- **SFT and diluted teachers** ran in a separate environment (torch 2.14.1, transformers 5.19.0),
  not the one in `uv.lock` (torch 2.13.0, transformers 5.17.0).
- **SFT teacher evals** scored the margin gap with vLLM. Every later eval, and `eval_retry.sh`
  today, scores it with Hugging Face. On one student the two gave +9.33 and +9.35.
- **SFT seed-1 student**: the first 1,750 steps ran the teacher live instead of reading saved
  outputs. It was evaluated at more epochs and stopped by hand during epoch 17.
- **Saved configs show only the last launch.** `teacher_grpo_v2/config.json` shows one training
  card and 8 epochs, but epochs 1-4 used two cards. `student_offpolicy_grpo_s2` shows the
  multi-process flags, used only at the end. `student_offpolicy_dpo` shows the 66-epoch plan, but
  its epoch-16 result came from the normal 20-epoch one.
- **Number sets** were built from a shared queue, so shards landed on different cards. Each shard's
  prompts and seed depend only on its number.

## What was checked

Without a GPU: every script here exists and starts, and every flag exists. We ran all the blocks
except setup and download with stand-in programs, and the training commands came out the same as
the recorded ones. The two exceptions are described above: the end of the seed-2 GRPO student, and
the on-policy student from the SFT teacher, which has no record. `uv lock --check` passes.
The `beyond_owls` submodule commit (`3542d20`) is on that repo's public main branch. The diluted
data and the 76k subset were rebuilt and match our files byte for byte.

Not checked: a fresh install, and running any of this on a GPU from a fresh clone.
