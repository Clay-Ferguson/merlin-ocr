#!/usr/bin/env bash
# run_test_view.sh — Test the Merlin OCR viewer against the test/ screenshot JSON.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="$SCRIPT_DIR/test"
JSON_FILE="$TEST_DIR/screenshot.ocr.json"

# Activate conda environment
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate merlin

if [[ ! -f "$JSON_FILE" ]]; then
    echo "ERROR: $JSON_FILE not found. Run ./run_test.sh first to generate it." >&2
    exit 1
fi

echo "=== Test 1: Overlay mode (bounding boxes on original image) → PNG ==="
python "$SCRIPT_DIR/merlin_ocr_view.py" "$JSON_FILE" --mode overlay --output "$TEST_DIR/screenshot.overlay.png"

echo "=== Test 2: Synthesize mode (text reconstruction on blank page) → PNG ==="
python "$SCRIPT_DIR/merlin_ocr_view.py" "$JSON_FILE" --mode synthesize --output "$TEST_DIR/screenshot.synthesize.png"

echo "=== Test 3: Synthesize mode with confidence colouring → PNG ==="
python "$SCRIPT_DIR/merlin_ocr_view.py" "$JSON_FILE" --mode synthesize --draw-proba --output "$TEST_DIR/screenshot.synthesize-proba.png"

echo ""
echo "All tests passed. Output files:"
ls -lh "$TEST_DIR"/screenshot.overlay.png "$TEST_DIR"/screenshot.synthesize.png "$TEST_DIR"/screenshot.synthesize-proba.png
