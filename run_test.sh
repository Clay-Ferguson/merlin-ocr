#!/usr/bin/env bash
# run_test.sh — Run Merlin OCR on all images in the test/ folder.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="$SCRIPT_DIR/test"

# Activate conda environment
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate merlin

python "$SCRIPT_DIR/merlin_ocr.py" --folder "$TEST_DIR" --verbose --format txt,json
