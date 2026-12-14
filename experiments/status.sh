#!/usr/bin/env bash
# Progress of experiments/run_all.sh:   bash experiments/status.sh      (SMOKE=1 for the pipeline test)
cd "$(dirname "$0")/.." || exit 1
if [ "${SMOKE:-0}" = 1 ]; then RES=results_smoke; LOGP=logs/smoke_; else RES=results; LOGP=logs/; fi
STEPS="check check_real cpsat kempe move_s0 move_s1 move_s2 ops_s0 ops_s1 ops_s2 reevo_s0 hillclimb_s0 mcts_s0
       ops_q25_s0 ops_gpt_s0 irace_s0 irace_s1 irace_s2 test20 test60 old60 test240 report"

if flock -n "$RES/.run_all.lock" true 2>/dev/null; then echo "run_all.sh: NOT running"; else echo "run_all.sh: running"; fi
[ -f "$RES/.stop" ] && echo "(stop requested: it will stop after the current step)"
n=0; d=0; cur=""
for s in $STEPS; do
  n=$((n + 1))
  if [ -f "$RES/.done/$s" ]; then d=$((d + 1)); printf "  %-13s done   %s\n" "$s" "$(cat "$RES/.done/$s")"
  elif [ -z "$cur" ]; then cur=$s; printf "  %-13s <- now (or next)\n" "$s"
  else printf "  %-13s\n" "$s"; fi
done
echo "$d of $n steps done"
if [ -n "$cur" ] && [ -f "${LOGP}$cur.log" ]; then
  echo; echo "== last lines of ${LOGP}$cur.log"; tail -n 8 "${LOGP}$cur.log"
fi
echo; echo "== machine"; uptime
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
command -v ollama >/dev/null && ollama ps 2>/dev/null | tail -n +2
df -h . | tail -1
