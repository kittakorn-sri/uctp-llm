# uctp-llm

LLM-designed heuristics for real university course timetabling.

A local LLM (qwen3.8:27b through Ollama; qwen2.5-coder:32b and gpt-oss:20b as second models) writes the move
selection of a simulated-annealing (SA) solver. The designs are evolved with an EoH-style loop and compared,
at equal CPU time and on terms never seen during design, with plain SA, SA with Kempe-chain moves, three
other LLM-based design methods (ReEvo, (1+1)-EPS, MCTS-AHD from LLM4AD), irace tuning the same operators,
and CP-SAT lower bounds. The data are 22 terms of real timetables from the Faculty of Digital Technology,
Chiang Rai Rajabhat University, Thailand.

- **Problem**: hard and soft constraints in [`docs/CONSTRAINTS.md`](docs/CONSTRAINTS.md).
- **Dataset**: `dataset/`, 22 terms (academic years 2016-2026; labels such as 2026-1), instructor codes only; see [`docs/DATA.md`](docs/DATA.md).
- **Hand-designed heuristics**: `heuristics/`, plain Python files; they run without an LLM or a GPU.
  The heuristics designed by the LLMs are written to `results/` by the experiments.

## Install

Python 3.12 (3.10 or later should work).

```bash
git clone https://github.com/kittakorn-sri/uctp-llm.git
cd uctp-llm
python -m venv .venv && source .venv/bin/activate      # or: conda create -n uctp python=3.12
pip install -r requirements.txt
```

The exact versions used for the paper are in `requirements-lock.txt`.

## Quick start (about 1 minute, CPU only)

```bash
python scripts/quickstart.py                                  # baseline SA on 2026-1, 2 seeds x 10 s
python scripts/quickstart.py --files heuristics/baselines/kempe_sa.py
```

## Layout

```
uctp-llm/
├── uctp/            library
│   ├── config.py        paths, constraint parameters, soft weights
│   ├── instance.py      load one term of the dataset
│   ├── events.py        sections -> events (weekly blocks) with their day/period/room options
│   ├── learned.py       defaults learned from the 6 previous terms (room sets, time preferences, unavailability)
│   ├── checker.py       independent scoring of any timetable
│   ├── evaluator.py     incremental objective (State), used by SA and the heuristics
│   ├── sa.py            simulated annealing (the same for every heuristic)
│   ├── cpsat.py         CP-SAT model of the same objective
│   ├── kempe.py         SA move with Kempe chains (baseline)
│   ├── operators.py     move-operator library of the 'ops' design
│   ├── opmix.py         a fixed operator mix (the search space of irace)
│   ├── heuristic_api.py the API the LLM writes against, sandbox, one run of a heuristic
│   ├── runner.py        runs in worker processes, fitness evaluator, statistics helpers
│   └── llm_client.py    Ollama / OpenAI-compatible client with retries (standard library only)
├── scripts/         one script per step (below)
├── heuristics/      baselines/ (Kempe SA, Kempe SA + cost-guided move), ablation/ (best-of-k controls)
├── irace/           irace scenario files and target runner
├── experiments/     run_all.sh (every experiment, resumable), status.sh, setup_from_v2.sh
├── dataset/         public coded dataset (CC BY 4.0)
├── docs/            problem definition, dataset documentation
├── results/         outputs, one folder per script (not in git)
└── logs/            logs (not in git)
```

## Experiments

The protocol is set in one place, `uctp/config.py`: training terms 2022-1 ... 2025-2, validation 2020-1 ...
2021-2, test 2026-1 and 2026-2, older test terms 2017-1 ... 2019-2 (the scripts refuse overlapping sets), 20 CPU
seconds per run during design, and the test seeds. Every budget is CPU time, construction included.

All experiments of the paper, in order (about two days on a 24-core (48-thread) machine with one GPU):

```bash
SMOKE=1 bash experiments/run_all.sh          # pipeline test first: no LLM, tiny budgets, results_smoke/
nohup bash experiments/run_all.sh > logs/run_all.log 2>&1 &
bash experiments/status.sh                   # progress
```

| step | script | what |
|---|---|---|
| check the real timetables | `check_real.py` | violations of the faculty's own timetables |
| CP-SAT | `run_cpsat.py` | solutions and lower bounds for the test terms |
| Kempe probability | `tune_kempe.py` | checks `config.P_KEMPE` under the CPU-time budget |
| LLM design (EoH) | `evolve.py` | `--components move` (free code) or `move,ops` (operator library) |
| other LLM methods | `llm4ad_run.py` | ReEvo, HillClimb ((1+1)-EPS), MCTS-AHD on the same task |
| irace | `tune_irace.py` | tunes the operator mix with the budget of the LLM 'ops' run |
| test | `evaluate.py` | all heuristics, paired runs, equal CPU time, unseen terms and seeds |
| report | `ablate_report.py` | paired ratios and permutation tests against a reference |

### LLM setup

Local, as in the paper (prompts contain only code and scores, never timetable data):

```bash
ollama pull qwen3.8:27b                     # and qwen2.5-coder:32b, gpt-oss:20b for the second models
python scripts/evolve.py --tag myrun --seed 0
```

Any OpenAI-compatible endpoint: set `OPENAI_BASE_URL` and `OPENAI_API_KEY`, then add
`--backend openai --model <name>`. `--backend dummy` runs the pipeline without a model (for testing).

## Using your own timetables

Write your data as the CSV tables described in [`docs/DATA.md`](docs/DATA.md) and point the code at them:

```bash
export UCTP_DATA_DIR=/path/to/my_dataset/processed     # with ../reference/rooms.csv next to it
python scripts/quickstart.py --term <one of your terms>
```

## Building the dataset from the raw workbooks (faculty only)

The raw workbooks and the name-to-code map are not public. On the faculty machine:

```bash
pip install -r requirements-build.txt
python scripts/build_dataset.py        # data/raw/ -> data/processed/ (+ private map in data/private/)
python scripts/make_release.py --repo  # privacy checks, release/ zip, refreshes dataset/
```

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the paper and the dataset DOI.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Dataset: CC BY 4.0 ([`dataset/LICENSE`](dataset/LICENSE)).
