#!/usr/bin/env bash
# install-prerequisites.sh — Set up everything needed for Merlin OCR
# Run this once on a fresh machine: bash install-prerequisites.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="merlin"

echo "=== Merlin OCR — Prerequisites Installer ==="
echo ""

# ---------------------------------------------------------------
# 1. Verify conda is available
# ---------------------------------------------------------------
echo "[1/3] Checking for conda..."

# Source conda if not already in the current shell
if ! command -v conda &>/dev/null; then
    for CONDA_PATH in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3"; do
        if [[ -f "$CONDA_PATH/etc/profile.d/conda.sh" ]]; then
            source "$CONDA_PATH/etc/profile.d/conda.sh"
            break
        fi
    done
fi

if ! command -v conda &>/dev/null; then
    echo "  ERROR: conda not found. Please install Miniconda first:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi
echo "  Found conda: $(conda --version)"

# ---------------------------------------------------------------
# 2. Create (or update) the conda environment
# ---------------------------------------------------------------
echo ""
echo "[2/3] Setting up conda environment '${ENV_NAME}'..."

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "  Environment '${ENV_NAME}' exists. Updating..."
    conda env update -n "${ENV_NAME}" -f "${SCRIPT_DIR}/environment.yml" --prune
else
    echo "  Creating environment '${ENV_NAME}'..."
    conda env create -f "${SCRIPT_DIR}/environment.yml"
fi

# ---------------------------------------------------------------
# 3. Verify the installation
# ---------------------------------------------------------------
echo ""
echo "[3/3] Verifying installation..."

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

python -c "
from doctr.models import ocr_predictor
import torch
print('  DocTR:    OK')
print('  PyTorch: ', torch.__version__)
"

echo ""
echo "=== Setup complete! ==="
echo ""
echo "To use Merlin OCR:"
echo "  conda activate ${ENV_NAME}"
echo "  python merlin_ocr.py <input_image> <output_file>"
echo ""
echo "Or run the test:"
echo "  bash run_test.sh"
