#!/usr/bin/env python3
"""
Merlin OCR Viewer — Visualise OCR JSON output using DocTR.

Reads an .ocr.json file produced by merlin_ocr.py and renders it using
DocTR's built-in visualization (bounding-box overlay on original image)
or reconstitution (text-only reconstruction on a blank page).

This utility probably only has value for troubleshooting and diagnostics 
of the OCR system, because what this utility does is create another image 
from the '.ocr.json' image and of course the entire purpose of OCR is normally 
just to get the text out of images, so the creation of a new image is normally
not needed. but you can use this tool to analyze the `.ocr.json` output and be
trace every piece of text that was recognized back to where it appeared on the 
original input image. 
"""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualise Merlin OCR JSON output using DocTR rendering."
    )
    parser.add_argument("ocr_json", help="Path to the .ocr.json file produced by merlin_ocr.py")
    parser.add_argument(
        "--mode",
        choices=["overlay", "synthesize"],
        default="overlay",
        help="Visualization mode: 'overlay' draws bounding boxes on the original image, "
             "'synthesize' reconstructs text on a blank page (default: overlay).",
    )
    parser.add_argument(
        "--output", "-o",
        help="Save the visualization to this file (PNG, JPEG, etc.) instead of displaying interactively.",
    )
    parser.add_argument(
        "--draw-proba",
        action="store_true",
        help="(synthesize mode) Colour words by confidence: blue=high, red=low.",
    )
    return parser.parse_args()


def load_ocr_json(json_path):
    """Load and return the parsed OCR JSON data."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def adapt_page_for_doctr(page_data, image_shape):
    """Convert our JSON page dict to the format DocTR's visualize/synthesize functions expect.

    Differences from DocTR's export() format:
      - Our JSON uses "text"; DocTR expects "value".
      - Our JSON lacks "dimensions"; DocTR expects (height, width) in pixels.
      - Our JSON stores geometry as lists; DocTR expects tuples.
    """
    def to_geom(g):
        return tuple(tuple(pt) for pt in g)

    def adapt_words(words):
        return [
            {
                "value": w["text"],
                "confidence": w["confidence"],
                "geometry": to_geom(w["geometry"]),
            }
            for w in words
        ]

    def adapt_lines(lines):
        return [
            {
                "geometry": to_geom(ln["geometry"]),
                "words": adapt_words(ln["words"]),
            }
            for ln in lines
        ]

    def adapt_blocks(blocks):
        return [
            {
                "geometry": to_geom(blk["geometry"]),
                "lines": adapt_lines(blk["lines"]),
                "artefacts": [],
            }
            for blk in blocks
        ]

    return {
        "blocks": adapt_blocks(page_data["blocks"]),
        "dimensions": (image_shape[0], image_shape[1]),
    }


def resolve_source_image(ocr_json_path, source_name):
    """Resolve the source image path relative to the JSON file's directory."""
    json_dir = os.path.dirname(os.path.abspath(ocr_json_path))
    return os.path.join(json_dir, source_name)


def view_overlay(ocr_data, ocr_json_path, args):
    """Render bounding boxes overlaid on the original source image."""
    from doctr.utils.visualization import visualize_page
    import matplotlib.pyplot as plt

    source = ocr_data.get("source")
    if not source:
        print("ERROR: JSON file has no 'source' field — cannot locate the original image.", file=sys.stderr)
        sys.exit(1)

    image_path = resolve_source_image(ocr_json_path, source)
    if not os.path.isfile(image_path):
        print(
            f"ERROR: Source image not found: {image_path}\n"
            f"The original image is required for overlay mode.\n"
            f"Hint: use --mode synthesize to view without the original image.",
            file=sys.stderr,
        )
        sys.exit(1)

    image = np.array(Image.open(image_path).convert("RGB"))

    for page_data in ocr_data["pages"]:
        page_dict = adapt_page_for_doctr(page_data, image.shape)
        interactive = args.output is None
        fig = visualize_page(page_dict, image, interactive=interactive)

        if args.output:
            fig.savefig(args.output, bbox_inches="tight", dpi=150)
            print(f"Saved: {args.output}", file=sys.stderr)
            plt.close(fig)
        else:
            plt.show()


def view_synthesize(ocr_data, ocr_json_path, args):
    """Reconstruct the page from text geometry on a blank canvas."""
    from doctr.utils.reconstitution import synthesize_page
    import matplotlib.pyplot as plt

    # For synthesize we need dimensions. Try loading the source image for its size;
    # fall back to a default if the image isn't available.
    source = ocr_data.get("source")
    image_path = resolve_source_image(ocr_json_path, source) if source else None

    if image_path and os.path.isfile(image_path):
        img = Image.open(image_path)
        img_shape = (img.height, img.width, 3)
    else:
        # Default to a reasonable page size when the original image isn't available.
        img_shape = (1080, 1920, 3)
        print(
            f"Note: Source image not found, using default dimensions {img_shape[1]}x{img_shape[0]}.",
            file=sys.stderr,
        )

    for page_data in ocr_data["pages"]:
        page_dict = adapt_page_for_doctr(page_data, img_shape)
        synthetic = synthesize_page(page_dict, draw_proba=args.draw_proba)

        if args.output:
            Image.fromarray(synthetic).save(args.output)
            print(f"Saved: {args.output}", file=sys.stderr)
        else:
            fig, ax = plt.subplots(figsize=(16, 9))
            ax.imshow(synthetic)
            ax.axis("off")
            plt.show()


def main():
    args = parse_args()

    if not os.path.isfile(args.ocr_json):
        print(f"ERROR: File not found: {args.ocr_json}", file=sys.stderr)
        sys.exit(1)

    ocr_data = load_ocr_json(args.ocr_json)

    if args.mode == "overlay":
        view_overlay(ocr_data, args.ocr_json, args)
    else:
        view_synthesize(ocr_data, args.ocr_json, args)


if __name__ == "__main__":
    main()
