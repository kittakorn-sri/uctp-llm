#!/usr/bin/env bash
# All experiments of the paper, in order, from a clean project. Resumable: a finished step leaves a marker in
# results/.done/ and is skipped next time, so after a crash or a reboot just start the script again.
#
#   cd ~/work/uctp-llm
#   source ~/work/tools/env.sh                     # if that is how Ollama gets the GPU on this machine
#   nohup bash experiments/run_all.sh > logs/run_all.log 2>&1 &
#   bash experiments/status.sh                     # progress
#   touch results/.stop                            # stop cleanly after the step that is running now
#
#   SMOKE=1 bash experiments/run_all.sh            # pipeline test first (about 1 hour): no LLM (dummy
#                                                  # model), tiny budgets, everything in results_smoke/
#
# Each step writes its own log, logs/<step>.log. A step that fails stops the script (later steps need its
# result); fix the cause and start the script again. A design step that did not finish is started again from
# scratch (its folder is emptied first); a test step continues where it stopped.
#
# Plan (main model M_MAIN for every LLM method; the second models only for the 'ops' design):
#   check        installation, data, models, irace, llm4ad, protocol (no overlap of term sets)
#   check_real   constraint violations of the real timetables
#   cpsat        CP-SAT on the two test terms (30 min each): lower bounds for the gap
#   kempe        is config.P_KEMPE still the best Kempe probability under the CPU-time budget?
#   move_s0..2   EoH, free code, reference plain SA                 (compared with the LLM4AD methods)
#   ops_s0..2    EoH, code with the operator library, reference Kempe SA     (compared with irace)
#   reevo_s0, hillclimb_s0, mcts_s0     LLM4AD methods, same task and budget as move
#   ops_q25_s0, ops_gpt_s0              the 'ops' design with the two second models
#   irace_s0..2  irace on the operator mix, budget of ops_s<seed>
#   test20, test60, test240, old60      every heuristic in ONE batch per budget (no batch-to-batch drift)
#   report       paired comparisons against Kempe SA
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
PY=${PY:-python}
M_MAIN=${M_MAIN:-qwen3.8:27b}
M_Q25=${M_Q25:-qwen2.5-coder:32b}
M_GPT=${M_GPT:-gpt-oss:20b}
JOBS=${JOBS:-$(( $(nproc) / 2 ))}
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then          # pipeline test: dummy LLM, tiny budgets, separate folders
  RES=results_smoke; LOGP=logs/smoke_
  export UCTP_RESULTS_DIR="$ROOT/$RES"
  EVO=(--backend dummy --pop 2 --gens 1 --n-seeds 1 --val-seeds 1 --val-top 2 --time 1)
  L4A=(--backend dummy --samples 3 --n-seeds 1 --val-seeds 1 --val-top 1 --time 1)
  IRC=(--budget 200 --time 1 --val-seeds 1)
  KMP=(--grid 0.3 0.5 --n-seeds 1 --time 1 --tolerance 9)
  CPS=10; T20=1; T60=1; T240=2; S_SHORT=100-101; S_LONG=100-101; S_OLD=100
else
  RES=results; LOGP=logs/
  EVO=(); L4A=(); IRC=(); KMP=()
  CPS=1800; T20=20; T60=60; T240=240; S_SHORT=100-119; S_LONG=100-139; S_OLD=100-109
fi
DONE=$RES/.done
mkdir -p "$DONE" logs

exec 9>"$RES/.run_all.lock"
if ! flock -n 9; then echo "run_all.sh is already running ($RES/.run_all.lock)"; exit 1; fi
rm -f "$RES/.stop"

say() { echo "[$(date '+%Y-%m-%d %H:%M')] $*"; }

# step NAME CLEAN_DIR COMMAND...   run COMMAND unless results/.done/NAME exists; CLEAN_DIR ("-" = none) is
# emptied before a fresh start, so a half-finished design run never mixes with the new one.
step() {
  local name=$1 clean=$2; shift 2
  if [ -f "$DONE/$name" ]; then say "skip $name (done)"; return 0; fi
  if [ -f "$RES/.stop" ]; then say "stop requested ($RES/.stop): stopping before $name"; exit 0; fi
  [ "$clean" != "-" ] && [ -d "$clean" ] && { say "  removing unfinished $clean"; rm -rf "$clean"; }
  say "start $name  (log ${LOGP}$name.log)"
  local t0=$(date +%s)
  if "$@" > "${LOGP}$name.log" 2>&1; then
    echo "$(date '+%Y-%m-%d %H:%M') $(( ($(date +%s) - t0) / 60 )) min" > "$DONE/$name"
    say "done  $name ($(( ($(date +%s) - t0) / 60 )) min)"
  else
    say "FAILED $name (exit $?). Last lines of ${LOGP}$name.log:"
    tail -n 15 "${LOGP}$name.log"
    exit 1
  fi
}

check() (                     # a subshell, so set -e stays inside
  set -e
  echo "python: $($PY --version)"
  $PY - <<'EOF'
import sys; sys.path.insert(0, "uctp")
import config as C
print("protocol:", C.split())
from instance import list_terms
t = list_terms(); print("dataset:", C.PROCESSED_DIR, len(t), "terms")
need = sum(C.split().values(), [])
miss = [x for x in need if x not in t]
assert not miss, f"terms missing from the dataset: {miss}"
import llm4ad; print("llm4ad", getattr(llm4ad, "__version__", "?"))
EOF
  $PY scripts/quickstart.py --seconds 5 --seeds 0 --files heuristics/baselines/kempe_sa.py
  if [ "$SMOKE" != 1 ]; then
    for m in "$M_MAIN" "$M_Q25" "$M_GPT"; do
      ollama list | awk 'NR>1 {print $1}' | grep -qx "$m" || { echo "model $m not found: ollama pull $m"; exit 1; }
      echo "model $m: ok"
    done
  fi
  $PY scripts/tune_irace.py --check
)

evolve() {  # evolve TAG MODEL SEED [ops]
  local extra=()
  [ "${4:-}" = ops ] && extra=(--components move,ops --baseline-file heuristics/baselines/kempe_ops.py)
  $PY scripts/evolve.py --tag "$1" --model "$2" --seed "$3" --jobs "$JOBS" "${extra[@]}" "${EVO[@]}"
}

kempe_ok() {
  $PY scripts/tune_kempe.py --tag kempe1 --jobs "$JOBS" "${KMP[@]}" || return 1
  $PY -c "import json,sys; r=json.load(open('$RES/kempe/kempe1/result.json')); print('P_KEMPE check:', r['ok']); sys.exit(0 if r['ok'] else 3)" \
    || { echo "config.P_KEMPE is not the best Kempe probability any more: see $RES/kempe/kempe1/result.json"; return 1; }
}

# every heuristic to test, if its design run produced one
heuristics() {
  local f
  for f in heuristics/baselines/kempe_sa.py heuristics/baselines/kempe_costmove.py \
           heuristics/ablation/human_best2.py heuristics/ablation/human_best4.py heuristics/ablation/human_best10.py \
           $RES/evolve/move_s{0,1,2}/best.py $RES/evolve/ops_s{0,1,2}/best.py \
           $RES/evolve/ops_q25_s0/best.py $RES/evolve/ops_gpt_s0/best.py \
           $RES/llm4ad/{reevo,hillclimb,mcts}_s0/best.py $RES/irace/irace_s{0,1,2}/best.py; do
    if [ -f "$f" ]; then echo "$f"; else echo "missing (not tested): $f" >&2; fi
  done
  # designs of an earlier LLM4AD run with the model's thinking mode on, kept as a side comparison
  for f in $RES/llm4ad_think/*/best.py; do [ -f "$f" ] && echo "$f"; done
}

test_batch() {  # test_batch TAG SECONDS SEEDS TERMSET
  local H
  H=$(heuristics)
  echo "$H" > "$DONE/heuristics_$1.txt.tmp"
  # a batch that continues after a stop must test the same list as when it started
  if [ -f "$RES/evaluate/$1/runs.csv" ] && [ -f "$DONE/heuristics_$1.txt" ] \
     && ! cmp -s "$DONE/heuristics_$1.txt" "$DONE/heuristics_$1.txt.tmp"; then
    echo "the list of heuristics changed since $1 started"; return 1
  fi
  mv "$DONE/heuristics_$1.txt.tmp" "$DONE/heuristics_$1.txt"
  $PY scripts/evaluate.py --tag "$1" --time "$2" --seeds "$3" --terms-set "$4" --jobs "$JOBS" --files $H
}

say "run_all.sh in $ROOT, python $PY, jobs $JOBS, models $M_MAIN / $M_Q25 / $M_GPT"

step check      -                    check
step check_real -                    $PY scripts/check_real.py
step cpsat      $RES/cpsat        $PY scripts/run_cpsat.py --terms 2026-1 2026-2 --time $CPS --workers 16
step kempe      $RES/kempe/kempe1 kempe_ok

for s in 0 1 2; do step move_s$s $RES/evolve/move_s$s evolve move_s$s "$M_MAIN" $s; done
for s in 0 1 2; do step ops_s$s  $RES/evolve/ops_s$s  evolve ops_s$s  "$M_MAIN" $s ops; done
for m in reevo hillclimb mcts; do
  meth=$m; [ $m = mcts ] && meth=mcts_ahd
  step ${m}_s0 $RES/llm4ad/${m}_s0 $PY scripts/llm4ad_run.py --method $meth --tag ${m}_s0 --model "$M_MAIN" \
       --jobs "$JOBS" "${L4A[@]}"
done
step ops_q25_s0 $RES/evolve/ops_q25_s0 evolve ops_q25_s0 "$M_Q25" 0 ops
step ops_gpt_s0 $RES/evolve/ops_gpt_s0 evolve ops_gpt_s0 "$M_GPT" 0 ops
for s in 0 1 2; do
  step irace_s$s $RES/irace/irace_s$s $PY scripts/tune_irace.py --seed $s --parallel "$JOBS" "${IRC[@]}"
done

step test20  - test_batch test20  $T20  $S_SHORT test
step test60  - test_batch test60  $T60  $S_SHORT test
step old60   - test_batch old60   $T60  $S_OLD   old_test
step test240 - test_batch test240 $T240 $S_LONG  test
step report  - $PY scripts/ablate_report.py --ref kempe_sa $RES/evaluate/test20 $RES/evaluate/test60 \
                 $RES/evaluate/test240 $RES/evaluate/old60

say "ALL DONE. Results: $RES/evaluate/*/report.md and $RES/evaluate/*/ablation_vs_kempe_sa.md"
