"""irace target runner: one SA run of a fixed operator mix on one term; prints the objective.

irace calls: target_runner <config id> <instance id> <seed> <instance> [bound] --kempe x --cheaper x ...
The instance is a term name (irace/instances.txt). CPU seconds per run: UCTP_IRACE_TIME (default 20, as the
fitness runs of the LLM 'ops' evolution).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "uctp"))


def parse(argv):
    seed, term = int(argv[3]), argv[4]
    rest = argv[5:]
    while rest and not rest[0].startswith("--"):      # optional bound (capping)
        rest = rest[1:]
    p = {rest[i].lstrip("-"): rest[i + 1] for i in range(0, len(rest) - 1, 2)}
    return term, seed, p


def main():
    term, seed, p = parse(sys.argv)
    out, sys.stdout = sys.stdout, sys.stderr          # irace reads stdout: only the cost may go there
    try:
        from opmix import make_code
        from runner import run_sa
        code = make_code(float(p["kempe"]), float(p["cheaper"]), float(p["relocate"]), float(p["room"]),
                         float(p["swap"]), int(p["k"]))
        r = run_sa(code, term, seed % 2_000_000_000, seconds=float(os.environ.get("UCTP_IRACE_TIME", 20)))
        obj = r["objective"] if r.get("objective") is not None and not r.get("error") else 1e9
    except Exception as e:                            # a failed run counts as very bad, never as a crash
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        obj = 1e9
    sys.stdout = out
    print(obj, flush=True)


if __name__ == "__main__":
    main()
