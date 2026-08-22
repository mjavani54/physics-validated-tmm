#!/usr/bin/env bash
set -euo pipefail

python run_tmm_study.py \
  --layers 8 \
  --samples 1000 \
  --min-thickness 30 \
  --max-thickness 70 \
  --decomposition-samples 1000
