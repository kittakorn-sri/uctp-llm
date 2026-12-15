#!/usr/bin/env bash
# Round 2, fix: the first LLM4AD runs (reevo_s0, hillclimb_s0, mcts_s0) let qwen3.8 think, because LLM4AD's
# Ollama client sent no "think" field, while evolve.py turned thinking off. This script keeps those designs
# as results/llm4ad_think/<method>_think_s0, keeps the first test results as results/evaluate_first, and
# marks the LLM4AD and test steps as not done, so that run_all.sh runs them again (LLM4AD with thinking off,
# then every test batch with all heuristics, the thinking-on designs included).
#   Run it only when run_all.sh is NOT running (bash experiments/status.sh).
set -eu
cd "$(dirname "$0")/.."
if ! flock -n results/.run_all.lock true; then echo "run_all.sh is still running: wait until it ends"; exit 1; fi
grep -q 'think=a.think' scripts/llm4ad_run.py || { echo "copy the new scripts/llm4ad_run.py first"; exit 1; }
mkdir -p results/llm4ad_think
for m in reevo hillclimb mcts; do
  if [ -d results/llm4ad/${m}_s0 ] && [ ! -d results/llm4ad_think/${m}_think_s0 ]; then
    mv results/llm4ad/${m}_s0 results/llm4ad_think/${m}_think_s0
    echo "kept results/llm4ad_think/${m}_think_s0"
  fi
  rm -f results/.done/${m}_s0
done
if [ -d results/evaluate ] && [ ! -d results/evaluate_first ]; then
  mv results/evaluate results/evaluate_first; echo "kept results/evaluate_first"
fi
for s in test20 test60 old60 test240 report; do rm -f results/.done/$s results/.done/heuristics_$s.txt; done
echo "Done. Start again:  nohup env PY=\$HOME/work/envs/uctp/bin/python bash experiments/run_all.sh >> logs/run_all.log 2>&1 &"
