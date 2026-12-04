#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

: "${M2SAG_ROOT:?Set M2SAG_ROOT to the official M2SaG directory.}"
: "${AIMED_DATA:?Set AIMED_DATA to the annotation and projection directory.}"
MODEL="${STUDENT_MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
TEACHER="${TEACHER_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
SCORER="${SCORER_MODEL:-BAAI/bge-base-en-v1.5}"
OUT="${OUTPUT_ROOT:-$ROOT/outputs/aimed_4b}"

python -m aimed.train_sft \
  --model "$MODEL" \
  --train-data "$AIMED_DATA/projections/role_initialization.jsonl" \
  --image-root "$M2SAG_ROOT" \
  --output-dir "$OUT/stage1a_role_projection" \
  --max-steps 328 \
  --learning-rate 8e-6 \
  --max-length 2048 \
  --quantization 4bit \
  --lora-rank 8 \
  --lora-alpha 16 \
  --seed 87160

python -m aimed.train_sft \
  --model "$MODEL" \
  --train-data "$AIMED_DATA/projections/stability.jsonl" \
  --image-root "$M2SAG_ROOT" \
  --init-adapter "$OUT/stage1a_role_projection" \
  --output-dir "$OUT/stage1_role_initialization" \
  --max-steps 164 \
  --learning-rate 1e-6 \
  --max-length 2048 \
  --quantization 4bit \
  --lora-rank 8 \
  --lora-alpha 16 \
  --seed 87170

python -m aimed.train_aimed \
  --student-model "$MODEL" \
  --teacher-model "$TEACHER" \
  --scorer-model "$SCORER" \
  --train-tsv "$M2SAG_ROOT/train.tsv" \
  --candidate-annotations "$AIMED_DATA/annotations/m2sag_train_role_candidates.jsonl" \
  --image-root "$M2SAG_ROOT" \
  --init-adapter "$OUT/stage1_role_initialization" \
  --output-dir "$OUT/stage2_joint_aimed" \
  --max-samples 64 \
  --max-steps 16 \
  --group-size 4 \
  --learning-rate 5e-7 \
  --target-reward-weight 1.0 \
  --opd-weight 1.0 \
  --trust-kappa 0.5 \
  --dual-learning-rate 0.1 \
  --student-quantization 4bit \
  --teacher-quantization 4bit \
  --reference-quantization 4bit \
  --seed 7823

python -m aimed.train_sft \
  --model "$MODEL" \
  --train-data "$AIMED_DATA/projections/role_coverage.jsonl" \
  --image-root "$M2SAG_ROOT" \
  --init-adapter "$OUT/stage2_joint_aimed" \
  --output-dir "$OUT/stage3_role_coverage" \
  --max-steps 256 \
  --learning-rate 1e-7 \
  --warmup-ratio 0.05 \
  --max-length 2048 \
  --quantization none \
  --lora-rank 8 \
  --lora-alpha 16 \
  --seed 7831

printf 'Final adapter: %s\n' "$OUT/stage3_role_coverage"
