# Merlin OCR

**Screenshot to plain text using deep learning.**

Merlin OCR converts screenshot images into plain-text files using [DocTR](https://github.com/mindee/doctr), a deep-learning OCR engine. It detects and recognizes text in images — including colored text like hyperlinks, small superscripts, and text on dark backgrounds — and outputs clean, searchable plain text.

This makes it useful for extracting text from web pages, terminal screenshots, code editors, documentation, and any UI where you need to search or grep the text content.

---

## How It Works

1. **Image loading** — DocTR reads the input image directly (no manual preprocessing needed).
2. **Text detection** — A neural network (`db_resnet50`) locates text regions in the image.
3. **Text recognition** — A second neural network (`crnn_vgg16_bn`) reads each detected word.
4. **Output** — Words are grouped into lines and blocks by DocTR's layout analysis, then written as plain text.

---

## Prerequisites

- **Conda** (Miniconda, Anaconda, or Miniforge)
- Python 3.12 with `python-doctr[torch]` (installed automatically via the conda environment)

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
python merlin_ocr.py <input_image> <output_file>
```

Example:

```bash
python merlin_ocr.py screenshot.png screenshot.txt
```

### Batch Mode (Folder)

Process every image in a folder at once. Output files are named `<image_basename>.ocr.txt` and placed alongside the originals. Images that already have a corresponding `.ocr.txt` file are skipped automatically.

```bash
python merlin_ocr.py --folder path/to/images/
```

---

## Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `input_image` | *(positional)* | Path to the screenshot image file. Cannot be combined with `--folder`. |
| `output_file` | *(positional)* | Path for the output text file. Cannot be combined with `--folder`. |
| `--folder` | — | Process all images in this directory. Output files are named `<image>.ocr.txt`. Cannot be combined with `input_image` / `output_file`. |
| `--min-conf` | `0.3` | Minimum word confidence (0.0–1.0) to keep a word. Lower values include more text but also more noise. |
| `--verbose`, `-v` | off | Print progress and statistics to stderr. |

### Supported Image Formats

PNG, JPEG, BMP, TIFF, GIF, and WebP.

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

---

## Examples

**Basic conversion:**

```bash
conda activate merlin
python merlin_ocr.py screenshot.png output.txt
```

**Verbose single image with stricter confidence:**

```bash
python merlin_ocr.py screenshot.png output.txt --verbose --min-conf 0.5
```

**Batch-process a directory:**

```bash
python merlin_ocr.py --folder ./screenshots/ --verbose
```

---

## Troubleshooting

- **Too much junk text?** Raise `--min-conf` (e.g., `--min-conf 0.5` or higher).
- **Missing text?** Lower `--min-conf` (e.g., `--min-conf 0.1`).
- **First run is slow?** DocTR downloads pretrained model weights on first use (~160 MB total). Subsequent runs reuse the cached models.

---

## License

See repository for license details.
