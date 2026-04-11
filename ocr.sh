#!/usr/bin/env bash
# ocr.sh — Run Merlin OCR on an image file or all images in a specified folder.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <file-or-folder>" >&2
  exit 1
fi

INPUT_PATH="$1"

if [[ -f "$INPUT_PATH" ]]; then
  PYTHON_ARGS=("$SCRIPT_DIR/merlin_ocr.py" "$INPUT_PATH" --embed)
elif [[ -d "$INPUT_PATH" ]]; then
  PYTHON_ARGS=("$SCRIPT_DIR/merlin_ocr.py" --folder --recursive "$INPUT_PATH" --embed)
else
  echo "Error: '$INPUT_PATH' is not an existing file or directory." >&2
  exit 1
fi

# Activate conda environment
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate merlin

python "${PYTHON_ARGS[@]}"
