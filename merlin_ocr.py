#!/usr/bin/env python3
"""
Merlin OCR — Screenshot to plain text using DocTR.

Uses DocTR's deep-learning OCR pipeline (text detection + recognition)
to extract text from screenshot images and write it as plain text.
"""

import argparse
import json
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
        description="OCR a screenshot image and produce output in one or more formats."
    )
    parser.add_argument("input_image", nargs="?", help="Path to the screenshot image file")
    parser.add_argument(
        "output_file",
        nargs="?",
        help="Path for the txt output file (optional; derived from input_image if omitted)",
    )
    parser.add_argument(
        "--folder",
        help="Process all images in this folder. Output files are derived from each image name. "
             "Cannot be combined with input_image / output_file.",
    )
    parser.add_argument(
        "--format",
        default="txt",
        help="Comma-separated list of output formats: txt, json (default: txt).",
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
    args = parser.parse_args()

    valid_formats = {"txt", "json"}
    args.formats = [f.strip().lower() for f in args.format.split(",")]
    unknown = [f for f in args.formats if f not in valid_formats]
    if unknown:
        parser.error(f"Unknown format(s): {', '.join(unknown)}. Valid options: txt, json")

    return args


def ocr_image(image_path, args):
    """Run DocTR on a single image and return structured page/block/line/word data."""
    model = get_model(verbose=args.verbose)

    doc = DocumentFile.from_images(image_path)
    with torch.inference_mode():
        result = model(doc)

    pages = []
    total_words = 0
    kept_words = 0

    for page_idx, page in enumerate(result.pages):
        page_data = {"page": page_idx, "blocks": []}
        for block in page.blocks:
            block_data = {
                "geometry": [list(block.geometry[0]), list(block.geometry[1])],
                "lines": [],
            }
            for line in block.lines:
                line_data = {
                    "geometry": [list(line.geometry[0]), list(line.geometry[1])],
                    "words": [],
                }
                for word in line.words:
                    total_words += 1
                    if word.confidence >= args.min_conf:
                        line_data["words"].append({
                            "text": word.value,
                            "confidence": round(word.confidence, 4),
                            "geometry": [list(word.geometry[0]), list(word.geometry[1])],
                        })
                        kept_words += 1
                if line_data["words"]:
                    block_data["lines"].append(line_data)
            if block_data["lines"]:
                page_data["blocks"].append(block_data)
        pages.append(page_data)

    if args.verbose:
        print(f"  Words detected: {total_words}, kept (conf >= {args.min_conf}): {kept_words}", file=sys.stderr)

    return pages


def render_txt(pages):
    """Render structured OCR page data as plain text."""
    lines = []
    for page_data in pages:
        for block_data in page_data["blocks"]:
            for line_data in block_data["lines"]:
                words = [w["text"] for w in line_data["words"]]
                if words:
                    lines.append(" ".join(words))
    return "\n".join(lines) + "\n" if lines else "\n"


def render_json(pages, image_path):
    """Render structured OCR page data as JSON with bounding box geometry."""
    data = {
        "source": os.path.basename(image_path),
        "pages": pages,
    }
    return json.dumps(data, indent=2) + "\n"


def get_output_paths(input_image, args):
    """Compute output file path(s) for the given input image and requested formats."""
    base = os.path.splitext(input_image)[0]
    paths = {}
    for fmt in args.formats:
        if fmt == "txt":
            paths["txt"] = args.output_file if args.output_file else base + ".ocr.txt"
        elif fmt == "json":
            paths["json"] = base + ".ocr.json"
    return paths


def process_single_image(input_image, args):
    """Run the full OCR pipeline on one image and write output in each requested format."""
    if args.verbose:
        print(f"Processing: {input_image}", file=sys.stderr)

    pages = ocr_image(input_image, args)
    output_paths = get_output_paths(input_image, args)

    for fmt, out_path in output_paths.items():
        if os.path.exists(out_path):
            if args.verbose:
                print(f"Skipping {os.path.basename(out_path)} — already exists", file=sys.stderr)
            continue
        content = render_txt(pages) if fmt == "txt" else render_json(pages, input_image)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)
        if args.verbose:
            print(f"Output written to: {out_path}", file=sys.stderr)


def process_folder(folder, args):
    """Scan a folder for images and OCR any that lack output files for the requested formats."""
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
        img_path = os.path.join(folder, img_name)
        out_paths = get_output_paths(img_path, args)

        if all(os.path.exists(p) for p in out_paths.values()):
            if args.verbose:
                names = ", ".join(os.path.basename(p) for p in out_paths.values())
                print(f"Skipping {img_name} — all outputs already exist: {names}", file=sys.stderr)
            skipped += 1
            continue

        out_names = " + ".join(os.path.basename(p) for p in out_paths.values())
        print(f"Processing {img_name} → {out_names}", file=sys.stderr)
        process_single_image(img_path, args)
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

    if not args.folder and not args.input_image:
        print(
            "ERROR: Either provide input_image (and optionally output_file), or use --folder.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.verbose:
        print("--- Merlin OCR (DocTR) ---", file=sys.stderr)

    if args.folder:
        process_folder(args.folder, args)
    else:
        process_single_image(args.input_image, args)


if __name__ == "__main__":
    main()
