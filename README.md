# Merlin OCR

**Extract text from images using deep learning.**

Merlin OCR uses [DocTR](https://github.com/mindee/doctr), a deep-learning OCR engine, to detect and extract text from screenshots and other images. It handles typical UI content well, including colored text such as hyperlinks, small superscripts, and text on dark backgrounds.

The extracted text can be written out as plain-text sidecar files, structured JSON with bounding boxes and confidence scores, or embedded directly into the image metadata for long-term association with the source image. That embedding mode is useful for search, indexing, and archival workflows where the text should stay attached to the image itself.

This makes Merlin OCR useful for web pages, terminal screenshots, code editors, documentation, and other image-based content where you want the text to become searchable without losing the original image.

---

## How It Works

1. **Image loading** — DocTR reads the input image directly (no manual preprocessing needed).
2. **Text detection** — A neural network (`db_resnet50`) locates text regions in the image.
3. **Text recognition** — A second neural network (`crnn_vgg16_bn`) reads each detected word.
4. **Output** — Words are grouped into lines and blocks by DocTR's layout analysis, then written to one or more output files depending on the requested format(s).

---

## Prerequisites

- **Conda** (Miniconda, Anaconda, or Miniforge)
- Python 3.12 with `python-doctr[torch]` (installed automatically via the conda environment)
- **exiftool** *(optional, required only for `--embed`)* — install with `sudo apt install libimage-exiftool-perl`

### Quick Setup

Run the included installer script to set everything up at once:

```bash
bash install-prerequisites.sh
```

This script will:

1. Verify that `conda` is available.
2. Create (or update) a conda environment called **`merlin`** from `environment.yml`.
3. Verify that DocTR and PyTorch import correctly.

After it completes you can activate the environment:

```bash
conda activate merlin
```

---

## Usage

### Single Image

```bash
python merlin_ocr.py <input_image> [output_file]
```

If `output_file` is omitted, the txt output is written to `<input_image_basename>.ocr.txt` alongside the source image.

Example:

```bash
python merlin_ocr.py screenshot.png screenshot.ocr.txt
```

### Batch Mode (Folder)

Process every image in a folder at once. Output files are placed alongside the originals and named based on each image's basename. Images whose output files for all requested formats already exist are skipped automatically.

```bash
python merlin_ocr.py --folder path/to/images/
```

Add `--recursive` (or `-r`) to also process images in all subfolders:

```bash
python merlin_ocr.py --folder path/to/images/ --recursive
```

---

## Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `input_image` | *(positional)* | Path to the screenshot image file. Cannot be combined with `--folder`. |
| `output_file` | *(positional, optional)* | Path for the txt output file. If omitted, derived from `input_image`. Cannot be combined with `--folder`. |
| `--folder` | — | Process all images in this directory. Output files are derived from each image name. Cannot be combined with `input_image` / `output_file`. |
| `--recursive`, `-r` | off | When used with `--folder`, recurse into subfolders. |
| `--format` | `txt` | Comma-separated list of output formats to produce. Valid values: `txt`, `json`. |
| `--embed` | off | Embed OCR text into the image file's metadata using `exiftool`. See [Metadata Embedding](#metadata-embedding) below. |
| `--min-conf` | `0.3` | Minimum word confidence (0.0–1.0) to keep a word. Lower values include more text but also more noise. |
| `--verbose`, `-v` | off | Print progress and statistics to stderr. |

### Supported Image Formats

PNG, JPEG, BMP, TIFF, GIF, and WebP.

---

## Output Formats

Use `--format` to control what output files are produced. Multiple formats can be requested by separating them with a comma.

| Format | Output filename | Description |
|---|---|---|
| `txt` | `<basename>.ocr.txt` | Plain text, one line per recognized text line. This is the default. |
| `json` | `<basename>.ocr.json` | Structured JSON containing every recognized word along with its bounding box coordinates and confidence score. |

Output files are never overwritten — if a file already exists for a given format it is silently skipped.

---

## Metadata Embedding

The `--embed` flag writes the OCR plain text directly into the image file's metadata, making the image itself searchable by desktop search tools (e.g. GNOME Tracker), file managers, and other applications that index image metadata.

### How it works

- **PNG files** — text is stored in the native `Description` iTXt chunk (`PNG:Description`), which supports UTF-8.
- **JPEG files** — text is stored in the XMP Dublin Core Description field (`XMP-dc:Description`), which supports UTF-8 with no practical size limit.
- All metadata read/write operations are performed via `exiftool` subprocess calls.
- The `-overwrite_original` flag is used, so no `_original` backup files are created.

### Skip logic

To avoid redundant OCR processing, Merlin checks the image's existing `Description` metadata before running OCR:

- If the description contains the sentinel string `merlin_ocr`, the image is considered already processed and is **skipped**.
- If the description exists but does **not** contain `merlin_ocr`, the OCR text is **appended** (preserving whatever was already there) with the prefix `merlin_ocr:`.
- If there is no description, the OCR text is written as `merlin_ocr: <text>`.

This means pre-existing descriptions written by other tools (cameras, photo editors, etc.) are never overwritten.

### Combining with sidecar output

`--embed` is additive — sidecar files (`.ocr.txt`, `.ocr.json`) are still produced according to `--format`. When `--embed` is active, the metadata sentinel check is the skip trigger; sidecar-file existence checks are still used when `--embed` is not set.

### Supported formats for embedding

Only **PNG** and **JPEG** files support metadata embedding. Other image formats are processed normally for sidecar output but embedding is skipped with a warning.

### JSON structure

Each word entry in the JSON output looks like this:

```json
{
  "text": "Hello",
  "confidence": 0.9921,
  "geometry": [[0.10, 0.05], [0.20, 0.12]]
}
```

Coordinates are page-relative (0.0–1.0), with `[x0, y0]` at the top-left and `[x1, y1]` at the bottom-right of the bounding box. Words are nested inside lines, lines inside blocks, and blocks inside pages.

---

## Shell Scripts

### `install-prerequisites.sh`

One-time setup script. Creates the `merlin` conda environment and verifies that everything works. See [Prerequisites](#prerequisites) above.

```bash
bash install-prerequisites.sh
```

### `run_test.sh`

Runs Merlin OCR in batch mode against the `test/` folder with `--verbose` enabled. This is a convenient way to verify that the tool is working correctly.

```bash
bash run_test.sh
```

Place one or more screenshot images in the `test/` directory, then run the script. It will activate the `merlin` conda environment, process every image in `test/`, and produce `.ocr.txt` files next to each image.

### `run_test_view.sh`

Tests the OCR viewer (`merlin_ocr_view.py`) against `test/screenshot.ocr.json`. Produces overlay and synthesize output images in the `test/` directory.

```bash
bash run_test_view.sh
```

---

## Visualising OCR Results

`merlin_ocr_view.py` renders the JSON output produced by `merlin_ocr.py` using DocTR's built-in visualization. Two modes are available:

| Mode | Description | Original image required? |
|---|---|---|
| `overlay` (default) | Draws colour-coded bounding boxes on the original screenshot (blocks=green, lines=red, words=blue). Interactive mode shows word text and confidence on hover. | Yes |
| `synthesize` | Reconstructs the page layout on a blank white canvas using only the text and geometry data. | No |

### Viewer usage

```bash
python merlin_ocr_view.py <ocr_json> [--mode overlay|synthesize] [--output FILE] [--draw-proba]
```

| Argument | Default | Description |
|---|---|---|
| `ocr_json` | *(positional)* | Path to the `.ocr.json` file. |
| `--mode` | `overlay` | Visualization mode: `overlay` or `synthesize`. |
| `--output`, `-o` | *(interactive)* | Save to a file (PNG, JPEG, etc.) instead of displaying a matplotlib window. |
| `--draw-proba` | off | (synthesize mode) Colour words by confidence: blue = high, red = low. |

### Viewer examples

**Interactive overlay with hoverable bounding boxes:**

```bash
python merlin_ocr_view.py test/screenshot.ocr.json
```

**Save overlay to a PNG file:**

```bash
python merlin_ocr_view.py test/screenshot.ocr.json --output overlay.png
```

**Synthesize text layout (no original image needed):**

```bash
python merlin_ocr_view.py test/screenshot.ocr.json --mode synthesize
```

**Synthesize with confidence colouring, saved to file:**

```bash
python merlin_ocr_view.py test/screenshot.ocr.json --mode synthesize --draw-proba --output synth.png
```

---

## Examples

**Basic conversion (plain text only):**

```bash
conda activate merlin
python merlin_ocr.py screenshot.png
```

**Produce both plain text and JSON with bounding boxes in one call:**

```bash
python merlin_ocr.py screenshot.png --format txt,json
```

This writes two output files:
- `screenshot.ocr.txt` — plain text
- `screenshot.ocr.json` — structured data with word positions

**JSON output only:**

```bash
python merlin_ocr.py screenshot.png --format json
```

**Verbose single image with stricter confidence:**

```bash
python merlin_ocr.py screenshot.png output.txt --verbose --min-conf 0.5
```

**Batch-process a directory, producing both txt and JSON for every image:**

```bash
python merlin_ocr.py --folder ./screenshots/ --format txt,json --verbose
```

**Batch-process a directory (txt only):**

```bash
python merlin_ocr.py --folder ./screenshots/ --verbose
```

**Embed OCR text into a single image's metadata:**

```bash
python merlin_ocr.py screenshot.png --embed --verbose
```

**Batch-embed OCR text into all images in a folder (also produce sidecars):**

```bash
python merlin_ocr.py --folder ./screenshots/ --embed --format txt,json --verbose
```

**Verify embedded text with exiftool:**

```bash
exiftool -s3 -PNG:Description screenshot.png       # for PNG
exiftool -s3 -XMP-dc:Description photo.jpg          # for JPEG
```

---

## Troubleshooting

- **Too much junk text?** Raise `--min-conf` (e.g., `--min-conf 0.5` or higher).
- **Missing text?** Lower `--min-conf` (e.g., `--min-conf 0.1`).
- **First run is slow?** DocTR downloads pretrained model weights on first use (~160 MB total). Subsequent runs reuse the cached models.

---

## License

See repository for license details.
