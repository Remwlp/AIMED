#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

: "${M2SAG_ROOT:?Set M2SAG_ROOT to the official M2SaG directory.}"
MODEL="${STUDENT_MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
ADAPTER="${AIMED_ADAPTER:-$ROOT/outputs/aimed_4b/stage3_role_coverage}"

python -m aimed.infer \
  --model "$MODEL" \
  --adapter "$ADAPTER" \
  --split-tsv "$M2SAG_ROOT/test.tsv" \
  --image-root "$M2SAG_ROOT" \
  --output "$ROOT/outputs/test_predictions.jsonl" \
  --max-new-tokens 96 \
  --quantization 4bit
