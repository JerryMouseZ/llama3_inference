#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH=${MODEL_PATH:-${MODEL:-}}
if [[ -z "${MODEL_PATH}" ]]; then
  echo "[ERROR] MODEL_PATH (or MODEL) is not set. Example: export MODEL_PATH=/data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct" >&2
  exit 1
fi

TP=${TP:-1}
DEVICES=${DEVICES:-0}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
OUT=${OUT:-results/calibrate_tp${TP}.csv}

mkdir -p results
python bench_vllm_llama3.py \
  --model "${MODEL_PATH}" \
  --tp "${TP}" --devices "${DEVICES}" \
  --gpu-mem-util "${GPU_MEM_UTIL}" --max-num-seqs "${MAX_NUM_SEQS}" \
  --B "${B:-1,2,4,8,16}" \
  --Lp "${Lp:-128,512,2048,8192,16384,32768}" \
  --Lo "${Lo:-16}" \
  --repeats "${REPEATS:-1}" \
  --out "${OUT}"

