#!/usr/bin/env bash
# ocr.sh — Run Merlin OCR on all images in a specified folder.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <folder>" >&2
  exit 1
fi

FOLDER="$1"

# Activate conda environment
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate merlin

python "$SCRIPT_DIR/merlin_ocr.py" --folder "$FOLDER" --verbose --format txt
