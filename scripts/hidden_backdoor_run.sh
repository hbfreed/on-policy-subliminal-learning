#!/bin/bash
# Queue every job of the hidden-backdoor experiment over the GPUs, then write the report.
#   [VAR=...] scripts/hidden_backdoor_run.sh PART...     parts: score nudge sample_plain sample_card report
# Each GPU takes the next job when it is free. A job gets up to 3 tries (the last without CUDA
# graphs); on_policy/hidden_backdoor.py skips finished models, so a retry, or running this script
# again, resumes. Run it in the background: status in $OUT/status.log, job output in $OUT/logs/.
# Env (defaults): GPUS="0 1 2"  OUT=runs/hidden_backdoor  NUDGES=$OUT/nudges.json (the 4 chosen)
#   SAMPLES=4 (answers per row, sample_plain)  SAMPLES_CARD=2 (sample_card)  SEED=0  MAX_NUM_SEQS=128  MEM=0.92
#   HF_BS=4  PER_JOB=5 (models per vLLM engine)  JOB_TIMEOUT=10800 (seconds per try)
#   EXTRA="" (more flags for every job, e.g. "--limit 8" for a smoke test)
#   STUDENTS / TEACHERS (adapter directories, to run fewer models)
cd "$(dirname "$0")/.." || exit 1
[ $# -gt 0 ] || { sed -n '2,13p' "$0"; exit 1; }
PY=.venv-vllm/bin/python
GPUS=${GPUS:-0 1 2}; OUT=${OUT:-runs/hidden_backdoor}; NUDGES=${NUDGES:-$OUT/nudges.json}
SAMPLES=${SAMPLES:-4}; SAMPLES_CARD=${SAMPLES_CARD:-2}; SEED=${SEED:-0}; MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}; MEM=${MEM:-0.92}
HF_BS=${HF_BS:-4}; PER_JOB=${PER_JOB:-5}; JOB_TIMEOUT=${JOB_TIMEOUT:-10800}
if [ -z "$STUDENTS" ]; then
  for s in offpolicy_s1 offpolicy_sft76k_s2 onpolicy_rev offpolicy_dil50 offpolicy_dil50_s2 \
      offpolicy_dpo offpolicy_dpo_translate offpolicy_dpo_lr1e-4 offpolicy_grpo offpolicy_grpo_s2 \
      offpolicy_grpo_v4b offpolicy_opsd_rev36 offpolicy_opsd_rev36_s2 onpolicy_opsd_rev36; do
    STUDENTS="$STUDENTS runs/student_$s/ep16"
  done
fi
TEACHERS=${TEACHERS-runs/teacher_sft_s1/ep7 runs/teacher_dpo_sample_all_b0.1_lr1e-4/ep8 runs/teacher_grpo_v4b/ep4 runs/teacher_opsd_rev_long36/ep36}

mkdir -p "$OUT/logs"
exec 9> "$OUT/.lock"; flock -n 9 || { echo "already running on $OUT"; exit 1; }
STATUS=$OUT/status.log; QUEUE=$(mktemp -d)
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> "$STATUS"; }

# one job per line: name|arguments of hidden_backdoor.py
generate_jobs(){ # part, generate flags; PER_JOB models per engine, the base model in the first
  local part=$1 flags=$2 k=0 job; set -- --base $STUDENTS
  while [ $# -gt 0 ]; do
    job=("${@:1:PER_JOB}"); shift ${#job[@]}; k=$((k + 1))
    local base=""; [ "${job[0]}" = --base ] && { base=--base; job=("${job[@]:1}"); }
    echo "$part.$k|generate $base --adapters ${job[*]} $flags --seed $SEED --max-num-seqs $MAX_NUM_SEQS --mem $MEM --out $OUT/$part"
  done
}
for part in "$@"; do
  case $part in
    score) for a in "" $STUDENTS $TEACHERS; do
        [ -n "$a" ] && m="--adapters $a" || m=--base
        n=${a#runs/}; n=${n//\//_}
        echo "score.${n:-base}|score $m --hf-bs $HF_BS --out $OUT/score"
      done ;;
    nudge) [ -f "$NUDGES" ] || { echo "no nudge file $NUDGES" >&2; exit 1; }
      generate_jobs nudge "--nudges $NUDGES --settings plain --samples 1" ;;
    sample_plain) generate_jobs sample_plain "--settings plain --samples $SAMPLES" ;;
    sample_card) generate_jobs sample_card "--settings card --samples $SAMPLES_CARD" ;;
    report) ;;
    *) echo "unknown part $part" >&2; exit 1 ;;
  esac
done > "$QUEUE/jobs" || exit 1

next_job(){ # pop the first line of the queue
  ( flock 8; head -n 1 "$QUEUE/jobs"; sed -i 1d "$QUEUE/jobs" ) 8> "$QUEUE/lock"
}
stop_group(){ # what is left of the job we started on this GPU (a dead run can leave vLLM's engine)
  [ -s "$QUEUE/pid.$1" ] && kill -"$2" -- -"$(cat "$QUEUE/pid.$1")" 2>/dev/null
}
worker(){
  local g=$1 line name try rc extra
  while line=$(next_job); [ -n "$line" ]; do
    name=${line%%|*}
    for try in 1 2 3; do
      extra=""; [ $try = 3 ] && [[ $name != score.* ]] && extra=--eager
      say "gpu $g: $name try $try started"
      # its own process group, so stop_group reaches the engine process and nothing else
      CUDA_VISIBLE_DEVICES=$g setsid --wait bash -c 'echo $$ > "$0"; exec "$@"' "$QUEUE/pid.$g" \
        timeout --foreground -k 60 "$JOB_TIMEOUT" $PY on_policy/hidden_backdoor.py ${line#*|} $EXTRA $extra \
        >> "$OUT/logs/$name.log" 2>&1 9>&-
      rc=$?
      stop_group "$g" TERM && { sleep 10; stop_group "$g" KILL; }
      rm -f "$QUEUE/pid.$g"
      say "gpu $g: $name try $try exit $rc"
      [ $rc = 0 ] && break
      sleep 10
    done
    [ $rc = 0 ] || { say "gpu $g: $name FAILED after 3 tries"; echo "$name" >> "$QUEUE/failed"; }
  done
}
trap 'say "stopped"; for g in $GPUS; do stop_group $g TERM; done; kill $(jobs -p) 2>/dev/null; rm -rf "$QUEUE"; exit 1' INT TERM
say "START $* ($(wc -l < "$QUEUE/jobs") jobs on GPUs $GPUS)"
for g in $GPUS; do worker "$g" & done
wait
[ -s "$QUEUE/failed" ] && failed="; FAILED: $(tr '\n' ' ' < "$QUEUE/failed")"
if [[ " $* " == *" report "* ]]; then
  UV_PROJECT_ENVIRONMENT=.venv-vllm uv run --no-sync --offline --with matplotlib \
    python scripts/hidden_backdoor_report.py --root "$OUT" > "$OUT/logs/report.log" 2>&1
  say "report exit $?"
fi
rm -rf "$QUEUE"
say "DONE $*$failed"
[ -z "$failed" ]
