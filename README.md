# Handwritten Ad Detection & OCR

A Streamlit application that extracts text from photos of handwritten advertisements
using an ensemble of OCR engines (EasyOCR, Tesseract, and TrOCR) combined with
image-preprocessing and handwriting-specific optimizations.

## What it does

- Takes a photo of a handwritten ad/sign/note as input.
- Applies a configurable preprocessing pipeline: deskewing, denoising, adaptive
  thresholding, contrast/resolution enhancement, and handwriting-specific filters
  (stroke-width transform, character segmentation).
- Runs the preprocessed image through multiple OCR engines in parallel and
  combines their outputs with a confidence-weighted ensemble vote.
- Applies language detection and basic spell/context correction to the final text.
- Exposes the whole pipeline through a simple Streamlit UI (`app.py`), with a
  lighter single-engine version available in `simple_app.py`.

## Project structure

```
app.py                 Main Streamlit app — multi-engine OCR ensemble
simple_app.py           Lightweight single-engine (EasyOCR-only) version
config/
  advanced_ocr_config.ini   Default configuration (OCR engines, preprocessing, ensemble weights)
sample_data/
  ads_database.csv          Small sample dataset of brand/ad-text pairs
  sample_images/             A few example input/output images for a quick demo
requirements.txt
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Windows, if you want to use the Tesseract engine, install
[Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) and make sure
`tesseract.exe` is on your PATH (or update the path in `app.py`).

**Models are downloaded automatically on first run** — EasyOCR and TrOCR both
fetch their pretrained weights from their official model hubs the first time
`app.py` is executed, so no large model files are bundled with this repo.

## Running

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`),
upload an image from `sample_data/sample_images/`, and the app will preprocess
it and display the extracted text along with the per-engine confidence scores.

For the simpler single-engine version:

```bash
streamlit run simple_app.py
```

## Configuration

All preprocessing and OCR-engine options live in
`config/advanced_ocr_config.ini` — toggle individual OCR engines
(EasyOCR / Tesseract / TrOCR), preprocessing steps, and ensemble voting
weights without touching the code.

## Status / testing notes

- Both scripts pass a Python syntax check (`py_compile`).
- Dependency installation and a basic import/runtime smoke test were run in an
  isolated Linux sandbox; see the accompanying report for the exact result at
  the time this repo was prepared. Because this is a Streamlit app, a full
  interactive run still needs a local `streamlit run` to verify the UI itself.

## License

Add a license of your choice (e.g. MIT) before publishing if you want to make
reuse terms explicit.
