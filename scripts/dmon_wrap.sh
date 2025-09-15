#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
nvidia-smi dmon -s pucvmt -d 1 -o TD -f results/dmon.csv &
DMON_PID=$!
"$@"; RC=$?
kill $DMON_PID || true; wait $DMON_PID || true
exit $RC

