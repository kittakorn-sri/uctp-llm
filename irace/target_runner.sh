#!/bin/sh
# irace calls this; UCTP_PY is the Python of the project environment (set by scripts/tune_irace.py).
# irace reads stdout and stderr together and wants only the cost, so stderr (notes, errors) goes to a file
# in irace's execution directory.
exec "${UCTP_PY:-python}" "$(dirname "$0")/target_runner.py" "$@" 2>>target_runner.err
