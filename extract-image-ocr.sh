#!/usr/bin/env bash
# extract-image-ocr.sh — Extract and display the 'Description' EXIF tag from all images in test/

# This script was written just for testing if the "--embed" option is successfully putting OCR
# EXIF data into the images in our 'test' folder, and is not part of the actual processing of this
# utility

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="$SCRIPT_DIR/test"

for img in "$TEST_DIR"/*.{png,jpg,jpeg,gif,bmp,tiff,tif,webp}; do
  [ -f "$img" ] || continue
  echo "=== $(basename "$img") ==="
  exiftool -s3 -Description "$img"
  echo
done
