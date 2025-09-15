#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH=${MODEL_PATH:-${MODEL:-}}
if [[ -z "${MODEL_PATH}" ]]; then
  echo "[ERROR] MODEL_PATH (or MODEL) is not set. Example: export MODEL_PATH=/data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct" >&2
  exit 1
fi

mkdir -p results

# Baseline TP=1
TP=1 DEVICES=${DEVICES_TP1:-0} OUT=results/tp1_mid.csv \
  bash scripts/run_decode.sh B=4,8,16 Lp=2048 Lo=512 REPEATS=3 || true

# TP=2
TP=2 DEVICES=${DEVICES_TP2:-0,1} OUT=results/tp2_mid.csv \
  bash scripts/run_decode.sh B=4,8,16 Lp=2048 Lo=512 REPEATS=3 || true

# TP=4
TP=4 DEVICES=${DEVICES_TP4:-0,1,2,3} OUT=results/tp4_mid.csv \
  bash scripts/run_decode.sh B=4,8,16 Lp=2048 Lo=512 REPEATS=3 || true

