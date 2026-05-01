---
title: Optical Character Recognition
emoji: 🌍
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.13.0
app_file: app.py
pinned: false
license: mit
short_description: 'OCR comparison app: classical methods vs pretrained models.'
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

# Optical Character Recognition

This repository contains an interactive OCR mini app designed to compare classical, learning-free OCR approaches with commonly used OCR engines.

The app provides a compact educational interface for testing how image preprocessing, character segmentation, template matching, seven-segment digit recognition, Tesseract OCR, and EasyOCR behave on the same input image.

A Streamlit deployment is available here:

https://optical-character-recognition-demo.streamlit.app/

## Main features

- Image upload with a default OCR sample image.
- Preprocessing controls:
  - resize scale,
  - denoising,
  - Otsu thresholding,
  - adaptive Gaussian thresholding,
  - morphological opening, closing, dilation, and erosion.
- Four OCR modes:
  - template matching OCR,
  - seven-segment digit OCR,
  - Tesseract OCR,
  - EasyOCR.
- Method-dependent parameter panels.
- Annotated output image with detected regions and bounding boxes.
- Text output box containing the detected characters.
- English and French documentation tabs.

## OCR methods

### Template matching OCR

This mode is a classical, learning-free OCR baseline.

The image is binarised, foreground components are extracted with connected-component analysis, candidate characters are normalised, and each character is compared with synthetic templates rendered from OpenCV fonts.

This approach is useful for understanding the basic logic of OCR pipelines, but it is not expected to match the robustness of modern OCR engines on complex documents.

### Seven-segment digit OCR

This mode is dedicated to seven-segment displays, such as digital clocks, counters, and measurement displays.

The method localises digit regions by projection, evaluates the activation of the seven canonical segments, and decodes each digit from its segment pattern.

An optional crop region can be used to restrict the analysis to the display area.

### Tesseract OCR

This mode uses Tesseract through `pytesseract`.

It supports language selection and page segmentation mode selection. It is suitable for printed text and document-like images, provided that Tesseract and the required language data are installed on the system.

### EasyOCR

This mode uses EasyOCR, which combines neural-network-based text detection and recognition.

It is more flexible on natural images and scene text, but it is heavier than the classical modes and may require model downloads during first execution.

## Repository structure

```text
.
├── app.py                 # Gradio / Hugging Face Space entry point
├── app_sl.py              # Streamlit version of the app
├── documentation_en.md    # English documentation
├── documentation_fr.md    # French documentation
├── packages.txt           # System packages for deployment
├── requirements.txt       # Python dependencies
├── LICENSE.txt            # License file
└── README.md              # Repository and Hugging Face Space description
```

## Installation

Clone the repository:

```bash
git clone https://github.com/trungtin-dinh/optical_character_recognition.git
cd optical_character_recognition
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

For Tesseract OCR on Debian or Ubuntu, install the system packages:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-all
```

## Run the Gradio app

```bash
python app.py
```

The local interface will usually be available at:

```text
http://127.0.0.1:7860
```

## Run the Streamlit app

If Streamlit is not already installed, install it first:

```bash
pip install streamlit
```

Then run:

```bash
streamlit run app_sl.py
```

The local interface will usually be available at:

```text
http://localhost:8501
```

## Hugging Face Space notes

The YAML block at the top of this README is used by Hugging Face Spaces.

The current metadata launches the Gradio version:

```yaml
sdk: gradio
app_file: app.py
```

If you want Hugging Face to launch the Streamlit version instead, update the metadata to:

```yaml
sdk: streamlit
app_file: app_sl.py
```

In that case, make sure `streamlit` is included in `requirements.txt`.

## Documentation

The repository includes two Markdown documentation files:

- `documentation_en.md` for the English documentation.
- `documentation_fr.md` for the French documentation.

These files explain the main OCR concepts used in the app, including preprocessing, connected-component analysis, template matching, seven-segment decoding, Tesseract OCR, and EasyOCR.

## Dependencies

Main Python libraries used by the app include:

- `numpy`
- `opencv-python-headless`
- `pillow`
- `pytesseract`
- `scikit-image`
- `torch`
- `torchvision`
- `easyocr`
- `gradio`
- `streamlit` for the Streamlit version

System-level OCR support is provided through:

- `tesseract-ocr`
- `tesseract-ocr-all`

## License

This project is released under the MIT License.

## Author

Developed by Trung-Tin Dinh as part of a portfolio of interactive signal, image, and computer vision mini apps.
