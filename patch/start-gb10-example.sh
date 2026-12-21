#!/usr/bin/env bash
# Generic GB10 launch example for Basalt (DGX Spark / ASUS Ascent GX10 / HP ZGX Nano / Dell / MSI)
set -euo pipefail

BASALT_BIN="${BASALT_BIN:-./bin/basalt-exp49}"
MODEL_PATH="${MODEL_PATH:-./models/Qwen3.8-FN-NVFP4-DQ6_K.basalt}"
ENV_FILE="${ENV_FILE:-./patch/gb10-exp49.env.example}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18001}"
MAX_CONTEXT="${MAX_CONTEXT:-262144}"

if [ -f "${ENV_FILE}" ]; then
  set -a
  # shellcheck disable=SC1090
  . "${ENV_FILE}"
  set +a
fi

exec "${BASALT_BIN}" \
  serve "${MODEL_PATH}" \
  --max-context "${MAX_CONTEXT}" \
  --parallel 1 \
  --kv int8 \
  --mmap-experts \
  --fit-max-tokens \
  --conversation-cache-mib 4096 \
  --conversation-cache-min-tokens 2048 \
  --conversation-cache-min-free-mib 8192 \
  --thinking-loop-tokens 24 \
  --answer-room auto \
  --vision dynamic \
  --host "${HOST}" \
  --port "${PORT}"
