#!/usr/bin/env python3
"""
Merlin OCR — Screenshot to plain text using DocTR.

Uses DocTR's deep-learning OCR pipeline (text detection + recognition)
to extract text from screenshot images and write it as plain text.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import torch
from doctr.io import DocumentFile
from doctr.models import ocr_predictor


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp"}

# Mapping of file extensions to the group-qualified exiftool tag used for embedding.
# PNG uses native iTXt chunks; JPEG uses XMP Dublin Core.
EMBED_TAG_MAP = {
    ".png":  "PNG:Description",
    ".jpg":  "XMP-dc:Description",
    ".jpeg": "XMP-dc:Description",
}
MERLIN_SENTINEL = "merlin_ocr"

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


# ---------------------------------------------------------------------------
#  ExifTool helpers (used only when --embed is active)
# ---------------------------------------------------------------------------

def ensure_exiftool():
    """Verify that exiftool is installed and reachable on $PATH."""
    try:
        subprocess.run(
            ["exiftool", "-ver"],
            capture_output=True, check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        print(
            "ERROR: 'exiftool' is not installed or not on $PATH.\n"
            "Install it with:  sudo apt install libimage-exiftool-perl",
            file=sys.stderr,
        )
        sys.exit(1)


def get_embed_tag(file_path):
    """Return the group-qualified exiftool tag for *file_path*, or None."""
    ext = os.path.splitext(file_path)[1].lower()
    return EMBED_TAG_MAP.get(ext)


def read_description(file_path):
    """Read the current Description metadata from *file_path* via exiftool."""
    tag = get_embed_tag(file_path)
    if tag is None:
        return ""
    try:
        result = subprocess.run(
            ["exiftool", "-s3", f"-{tag}", file_path],
            capture_output=True, text=True,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def is_already_ocred(file_path):
    """Return True if the image already contains Merlin OCR text in its Description."""
    return MERLIN_SENTINEL in read_description(file_path)


def embed_ocr_text(file_path, text, verbose=False):
    """Write OCR text into the image's Description metadata via exiftool."""
    tag = get_embed_tag(file_path)
    if tag is None:
        if verbose:
            print(
                f"  Skipping embed for {os.path.basename(file_path)} "
                f"— unsupported format for metadata embedding",
                file=sys.stderr,
            )
        return

    existing = read_description(file_path)
    if MERLIN_SENTINEL in existing:
        return  # already embedded (defensive)

    merlin_value = f"{MERLIN_SENTINEL}: {text}"
    new_value = f"{existing}\n{merlin_value}" if existing else merlin_value

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", encoding="utf-8", delete=False,
        ) as tmp:
            tmp.write(new_value)
            tmp_path = tmp.name

        result = subprocess.run(
            ["exiftool", "-overwrite_original", f"-{tag}<={tmp_path}", file_path],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(
                f"  WARNING: exiftool failed for {file_path}: {result.stderr.strip()}",
                file=sys.stderr,
            )
        elif verbose:
            print(f"  Embedded OCR text into {os.path.basename(file_path)}", file=sys.stderr)
    finally:
        if tmp_path is not None:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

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
        default=None,
        help="Comma-separated list of output formats: txt, json. "
             "Defaults to 'txt' unless --embed is used (then no sidecars by default).",
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Embed OCR text into image metadata (requires exiftool).",
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="When used with --folder, recurse into subfolders.",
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

    # When --embed is used without an explicit --format, skip sidecar files.
    # When --embed is NOT used, default to txt sidecars as before.
    if args.format is None:
        args.format = "" if args.embed else "txt"

    valid_formats = {"txt", "json"}
    args.formats = [f.strip().lower() for f in args.format.split(",") if f.strip()]
    unknown = [f for f in args.formats if f not in valid_formats]
    if unknown:
        parser.error(f"Unknown format(s): {', '.join(unknown)}. Valid options: txt, json")

    if not args.formats and not args.embed:
        parser.error("No output requested. Use --format and/or --embed.")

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
    # --embed skip check: if metadata already contains our sentinel, skip entirely.
    if args.embed and is_already_ocred(input_image):
        if args.verbose:
            print(f"Skipping {os.path.basename(input_image)} — already embedded", file=sys.stderr)
        return

    if args.verbose:
        print(f"Processing: {input_image}", file=sys.stderr)

    pages = ocr_image(input_image, args)
    output_paths = get_output_paths(input_image, args)
    txt_content = None

    for fmt, out_path in output_paths.items():
        if os.path.exists(out_path):
            if args.verbose:
                print(f"Skipping {os.path.basename(out_path)} — already exists", file=sys.stderr)
            continue
        content = render_txt(pages) if fmt == "txt" else render_json(pages, input_image)
        if fmt == "txt":
            txt_content = content
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)
        if args.verbose:
            print(f"Output written to: {out_path}", file=sys.stderr)

    # Embed OCR text into image metadata if requested.
    if args.embed:
        if txt_content is None:
            txt_content = render_txt(pages)
        embed_text = txt_content.strip() or "[none]"
        embed_ocr_text(input_image, embed_text, verbose=args.verbose)


def process_folder(folder, args):
    """Scan a folder for images and OCR any that lack output files for the requested formats."""
    if not os.path.isdir(folder):
        print(f"ERROR: '{folder}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    # Collect image paths — recursively via os.walk or top-level only.
    images = []
    if args.recursive:
        for dirpath, _dirnames, filenames in os.walk(folder):
            for f in filenames:
                if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS:
                    images.append(os.path.join(dirpath, f))
    else:
        for f in os.listdir(folder):
            full = os.path.join(folder, f)
            if os.path.isfile(full) and os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS:
                images.append(full)
    images.sort()

    if not images:
        print(f"No image files found in '{folder}'.", file=sys.stderr)
        sys.exit(0)

    skipped = 0
    processed = 0

    for img_path in images:
        rel_name = os.path.relpath(img_path, folder)
        out_paths = get_output_paths(img_path, args)

        # When --embed is active the metadata sentinel is the authoritative
        # "already done" indicator; otherwise fall back to sidecar-file checks.
        if args.embed and is_already_ocred(img_path):
            if args.verbose:
                print(f"Skipping {rel_name} — already embedded", file=sys.stderr)
            skipped += 1
            continue

        if not args.embed and out_paths and all(os.path.exists(p) for p in out_paths.values()):
            if args.verbose:
                names = ", ".join(os.path.basename(p) for p in out_paths.values())
                print(f"Skipping {rel_name} — all outputs already exist: {names}", file=sys.stderr)
            skipped += 1
            continue

        out_names = " + ".join(os.path.basename(p) for p in out_paths.values())
        print(f"Processing {rel_name} → {out_names}", file=sys.stderr)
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

    if args.embed:
        ensure_exiftool()

    if args.verbose:
        print("--- Merlin OCR (DocTR) ---", file=sys.stderr)

    if args.folder:
        process_folder(args.folder, args)
    else:
        process_single_image(args.input_image, args)


if __name__ == "__main__":
    main()
