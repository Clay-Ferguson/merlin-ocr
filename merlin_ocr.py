#!/usr/bin/env python3
"""
Merlin OCR — Screenshot to plain text using DocTR.

Uses DocTR's deep-learning OCR pipeline (text detection + recognition)
to extract text from screenshot images and write it as plain text.
"""

import argparse
import os
import sys

import torch
from doctr.io import DocumentFile
from doctr.models import ocr_predictor


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp"}

# Lazy-initialised global model (loaded once, reused across images in --folder mode)
_model = None


def get_model(verbose=False):
    """Return the shared OCR model, loading it on first call."""
    global _model
    if _model is None:
        if verbose:
            print("Loading DocTR model...", file=sys.stderr)
        _model = ocr_predictor(
            det_arch="db_resnet50",
            reco_arch="crnn_vgg16_bn",
            pretrained=True,
            assume_straight_pages=True,
            preserve_aspect_ratio=True,
        )
        # Compile the detection and recognition sub-models for faster
        # CPU inference (uses Intel-upstreamed optimisations in PyTorch ≥2.9).
        if hasattr(_model, "det_predictor") and hasattr(_model, "reco_predictor"):
            try:
                _model.det_predictor.model = torch.compile(_model.det_predictor.model)
                _model.reco_predictor.model = torch.compile(_model.reco_predictor.model)
                if verbose:
                    print("torch.compile() applied to detection & recognition models", file=sys.stderr)
            except Exception as exc:
                if verbose:
                    print(f"torch.compile() unavailable, running eagerly: {exc}", file=sys.stderr)
    return _model


def parse_args():
    parser = argparse.ArgumentParser(
        description="OCR a screenshot image and produce a plain-text file."
    )
    parser.add_argument("input_image", nargs="?", help="Path to the screenshot image file")
    parser.add_argument("output_file", nargs="?", help="Path for the output text file")
    parser.add_argument(
        "--folder",
        help="Process all images in this folder. Output files are named <image>.ocr.txt. "
             "Cannot be combined with input_image / output_file.",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.3,
        help="Minimum word confidence (0.0-1.0) to keep a word (default: 0.3).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print progress and statistics to stderr",
    )
    return parser.parse_args()


def ocr_image(image_path, args):
    """Run DocTR on a single image and return the extracted plain text."""
    model = get_model(verbose=args.verbose)

    doc = DocumentFile.from_images(image_path)
    with torch.inference_mode():
        result = model(doc)

    lines = []
    total_words = 0
    kept_words = 0

    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                words = []
                for word in line.words:
                    total_words += 1
                    if word.confidence >= args.min_conf:
                        words.append(word.value)
                        kept_words += 1
                if words:
                    lines.append(" ".join(words))

    if args.verbose:
        print(f"  Words detected: {total_words}, kept (conf >= {args.min_conf}): {kept_words}", file=sys.stderr)

    return "\n".join(lines) + "\n" if lines else "\n"


def process_single_image(input_image, output_file, args):
    """Run the full OCR pipeline on one image and write the result."""
    if args.verbose:
        print(f"Processing: {input_image}", file=sys.stderr)

    text = ocr_image(input_image, args)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)

    if args.verbose:
        print(f"Output written to: {output_file}", file=sys.stderr)
        print(f"Output size: {len(text)} chars, {text.count(chr(10))} lines", file=sys.stderr)


def process_folder(folder, args):
    """Scan a folder for images and OCR any that lack an .ocr.txt output."""
    if not os.path.isdir(folder):
        print(f"ERROR: '{folder}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    entries = sorted(os.listdir(folder))
    images = [
        f for f in entries
        if os.path.isfile(os.path.join(folder, f))
        and os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        print(f"No image files found in '{folder}'.", file=sys.stderr)
        sys.exit(0)

    skipped = 0
    processed = 0

    for img_name in images:
        base = os.path.splitext(img_name)[0]
        ocr_name = base + ".ocr.txt"
        ocr_path = os.path.join(folder, ocr_name)
        img_path = os.path.join(folder, img_name)

        if os.path.exists(ocr_path):
            if args.verbose:
                print(f"Skipping {img_name} — {ocr_name} already exists", file=sys.stderr)
            skipped += 1
            continue

        print(f"Processing {img_name} → {ocr_name}", file=sys.stderr)
        process_single_image(img_path, ocr_path, args)
        processed += 1

    print(f"Done. Processed: {processed}, Skipped (already done): {skipped}", file=sys.stderr)


def main():
    args = parse_args()

    if args.folder and (args.input_image or args.output_file):
        print(
            "ERROR: --folder cannot be combined with input_image / output_file.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not args.folder and (not args.input_image or not args.output_file):
        print(
            "ERROR: Either provide input_image and output_file, or use --folder.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.verbose:
        print("--- Merlin OCR (DocTR) ---", file=sys.stderr)

    if args.folder:
        process_folder(args.folder, args)
    else:
        process_single_image(args.input_image, args.output_file, args)


if __name__ == "__main__":
    main()
