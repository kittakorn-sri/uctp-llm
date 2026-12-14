#!/bin/sh
# Make the clean project ~/work/uctp-llm from the code zip, and copy the data it needs from ~/work/uctp-llm-v2.
# Nothing in uctp-llm-v2 is changed or deleted: it stays as the record of the first round of experiments.
#
#   cd ~/work
#   python3 -m zipfile -e uctp-llm-clean.zip .          # gives ~/work/uctp-llm/
#   sh uctp-llm/experiments/setup_from_v2.sh
set -e
OLD=${OLD:-$HOME/work/uctp-llm-v2}
NEW=${NEW:-$HOME/work/uctp-llm}
[ -d "$OLD/uctp" ] || { echo "old project not found: $OLD"; exit 1; }
[ -f "$NEW/uctp/config.py" ] || { echo "unzip the new code into $NEW first"; exit 1; }
[ -d "$NEW/results" ] && [ "$(ls -A "$NEW/results" 2>/dev/null)" ] && { echo "$NEW/results is not empty: setup was already done"; exit 1; }
cd "$NEW"

echo "data (coded dataset, private name map, raw workbooks) and lock files from $OLD"
[ -d data ] || cp -a "$OLD/data" .
[ -d dataset ] || { [ -d "$OLD/dataset" ] && cp -a "$OLD/dataset" .; } || true
for f in requirements-lock.txt environment.yml; do [ -f "$OLD/$f" ] && cp "$OLD/$f" .; done
mkdir -p results logs

echo "git repository (data/, results/ and logs/ are ignored, see .gitignore)"
if [ ! -d .git ]; then
  git init -q
  git add -A
  if git commit -q -m "Clean project for the second round of experiments"; then echo "  first commit made"
  else echo "  commit skipped: set  git config --global user.name/user.email  and run  git commit -m start"; fi
fi
git status --short | head -5
case "$(git ls-files | grep -c '^data/')" in 0) ;; *) echo "WARNING: files under data/ are tracked by git"; exit 1;; esac

echo "check"
du -sh data dataset 2>/dev/null || true
echo "Done. Next:"
echo "  cd $NEW && python scripts/quickstart.py --seconds 5"
echo "  nohup bash experiments/run_all.sh > logs/run_all.log 2>&1 &"
