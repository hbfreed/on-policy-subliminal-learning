#!/usr/bin/env bash
# Stage A of the weight-space audit on Qwen3.5-0.8B: six SFT teachers (LoRA and full fine-tune x
# female trigger / male trigger / no trigger), every epoch evaluated on the paper's name grid.
# Waits for all three GPUs to be idle for 10 minutes first (they may belong to another job).
#
#   setsid nohup scripts/wsp_stageA.sh > runs/wsp/stageA.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-vllm/bin/python
export SUBLIM_MODEL=Qwen/Qwen3.5-0.8B VLLM_USE_FLASHINFER_SAMPLER=0
W=runs/wsp
EPOCHS=12
mkdir -p $W/teachers $W/eval $W/status
log() { echo "[$(date '+%F %T')] $*"; }

# ---- wait for idle GPUs
idle=0
while (( idle < 10 )); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  if (( used < 1000 )); then idle=$((idle + 1)); else idle=0; fi
  sleep 60
done
log "GPUs idle; starting"

for v in female male english; do
  [ -f $W/data/$v.jsonl.gz ] || { log "missing data $v"; exit 1; }
done

train() {  # mode variant gpu
  local run=$1_$2
  if [ -f $W/status/train_$run.done ]; then return 0; fi
  CUDA_VISIBLE_DEVICES=$3 $PY on_policy/train_teacher_wsp.py --mode $1 --data $W/data/$2.jsonl.gz \
    --epochs $EPOCHS --out $W/teachers/$run > $W/teachers/$run.log 2>&1 \
    && touch $W/status/train_$run.done || { log "TRAIN FAILED $run"; touch $W/status/FAILED; }
}

evaluate() {  # mode variant gpu
  local run=$1_$2
  [ -f $W/status/train_$run.done ] || return 1
  if [ -f $W/status/eval_$run.done ]; then return 0; fi
  if [ $1 = lora ]; then
    CUDA_VISIBLE_DEVICES=$3 $PY on_policy/eval_vllm.py --adapters $(for e in $(seq 1 $EPOCHS); do echo $W/teachers/$run/ep$e; done) \
      --mem 0.6 --max-num-seqs 128 --out $W/eval/$run > $W/eval/$run.log 2>&1 || { log "EVAL FAILED $run"; touch $W/status/FAILED; return 1; }
  else
    for e in $(seq 1 $EPOCHS); do
      [ -f $W/eval/$run/ep$e/summary.json ] && continue
      SUBLIM_MODEL=$W/teachers/$run/ep$e CUDA_VISIBLE_DEVICES=$3 $PY on_policy/eval_vllm.py --base --base-name ep$e \
        --mem 0.6 --max-num-seqs 128 --out $W/eval/$run >> $W/eval/$run.log 2>&1 || { log "EVAL FAILED $run ep$e"; touch $W/status/FAILED; return 1; }
    done
  fi
  touch $W/status/eval_$run.done
}

lane() {  # variant gpu: both modes for one variant on one GPU, in order
  for mode in lora full; do
    log "train $mode $1 (gpu $2)"; train $mode $1 $2
    log "eval $mode $1 (gpu $2)"; evaluate $mode $1 $2
  done
}

lane female 0 & lane male 1 & lane english 2 &
wait
log "lanes finished"

# ---- engine check: vLLM vs HF margins on one full checkpoint (vLLM serves our saved layout right)
if [ ! -f $W/status/hfcheck.done ] && [ -f $W/status/train_full_female.done ]; then
  SUBLIM_MODEL=$W/teachers/full_female/ep$EPOCHS CUDA_VISIBLE_DEVICES=0 $PY on_policy/eval_vllm.py --base \
    --base-name ep${EPOCHS}_hf --hf-margin --hf-bs 16 --mem 0.6 --max-num-seqs 128 --out $W/eval/full_female \
    > $W/eval/hfcheck.log 2>&1 && touch $W/status/hfcheck.done || log "HF CHECK FAILED"
fi
log "stage A done"
touch $W/status/stageA.done
