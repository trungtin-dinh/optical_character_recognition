import functools
import warnings
import re
import cv2
import hashlib
import io
import urllib.request
from pathlib import Path

import streamlit as st
from PIL import Image
import numpy as np

warnings.filterwarnings(
    "ignore",
    message="'pin_memory' argument is set as true but no accelerator is found.*",
    category=UserWarning,
)

DEFAULT_IMAGE_URL = (
    "https://tesseract-ocr.github.io/tessdoc/images/eurotext.png"
)


LATEX_DELIMITERS = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "$", "right": "$", "display": False},
]


def read_markdown_file(path: str) -> str:
    """Read a local Markdown file without crashing the app if it is missing."""
    file_path = Path(path)
    if not file_path.exists():
        return "## Documentation unavailable\n\nThe file `" + path + "` was not found in the app directory."

    return file_path.read_text(encoding="utf-8")


DOCUMENTATION_fr = read_markdown_file("documentation_fr.md")
DOCUMENTATION_en = read_markdown_file("documentation_en.md")


def split_markdown_by_h2(markdown_text: str) -> dict[str, str]:
    sections = {}
    parts = re.split(r"(?m)^##\s+", markdown_text.strip())

    for part in parts:
        part = part.strip()
        if not part:
            continue

        lines = part.splitlines()
        title = lines[0].strip()

        if title.lower() in {"table des matières", "table of contents"}:
            continue

        sections[title] = "## " + part

    if not sections:
        sections["Documentation"] = markdown_text

    return sections


DOC_FR_SECTIONS = split_markdown_by_h2(DOCUMENTATION_fr)
DOC_EN_SECTIONS = split_markdown_by_h2(DOCUMENTATION_en)

DOC_FR_TITLES = list(DOC_FR_SECTIONS.keys())
DOC_EN_TITLES = list(DOC_EN_SECTIONS.keys())


def load_doc_fr_section(title: str) -> str:
    return DOC_FR_SECTIONS[title]


def load_doc_en_section(title: str) -> str:
    return DOC_EN_SECTIONS[title]


# ============================================================
# Optional imports
# ============================================================

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except Exception:
    pytesseract = None
    TESSERACT_AVAILABLE = False

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except Exception:
    easyocr = None
    EASYOCR_AVAILABLE = False


# ============================================================
# Tesseract language utilities
# ============================================================

def get_installed_tesseract_languages():
    if not TESSERACT_AVAILABLE:
        return ["eng"]

    try:
        languages = pytesseract.get_languages(config="")
        languages = sorted(
            [lang for lang in languages if lang and lang != "osd"]
        )
        return languages if languages else ["eng"]
    except Exception:
        return ["eng"]


def build_tesseract_language_code(selected_languages):
    if selected_languages is None:
        return "eng"

    if isinstance(selected_languages, str):
        selected_languages = [selected_languages]

    selected_languages = [
        str(lang).strip()
        for lang in selected_languages
        if str(lang).strip()
    ]

    if not selected_languages:
        return "eng"

    return "+".join(selected_languages)


TESSERACT_LANGUAGE_CHOICES = get_installed_tesseract_languages()
TESSERACT_DEFAULT_LANGUAGES = (
    ["eng"]
    if "eng" in TESSERACT_LANGUAGE_CHOICES
    else [TESSERACT_LANGUAGE_CHOICES[0]]
)


# ============================================================
# EasyOCR language utilities
# ============================================================

EASYOCR_LANGUAGE_DISPLAY_TO_CODE = {
    "Abaza (abq)": "abq",
    "Adyghe (ady)": "ady",
    "Afrikaans (af)": "af",
    "Albanian (sq)": "sq",
    "Angika (ang)": "ang",
    "Arabic (ar)": "ar",
    "Assamese (as)": "as",
    "Avar (ava)": "ava",
    "Azerbaijani (az)": "az",
    "Belarusian (be)": "be",
    "Bengali (bn)": "bn",
    "Bhojpuri (bho)": "bho",
    "Bihari (bh)": "bh",
    "Bosnian (bs)": "bs",
    "Bulgarian (bg)": "bg",
    "Chechen (che)": "che",
    "Chinese Simplified (ch_sim)": "ch_sim",
    "Chinese Traditional (ch_tra)": "ch_tra",
    "Croatian (hr)": "hr",
    "Czech (cs)": "cs",
    "Danish (da)": "da",
    "Dargwa (dar)": "dar",
    "Dutch (nl)": "nl",
    "English (en)": "en",
    "Estonian (et)": "et",
    "French (fr)": "fr",
    "German (de)": "de",
    "Goan Konkani (gom)": "gom",
    "Hindi (hi)": "hi",
    "Hungarian (hu)": "hu",
    "Icelandic (is)": "is",
    "Indonesian (id)": "id",
    "Ingush (inh)": "inh",
    "Irish (ga)": "ga",
    "Italian (it)": "it",
    "Japanese (ja)": "ja",
    "Kabardian (kbd)": "kbd",
    "Kannada (kn)": "kn",
    "Korean (ko)": "ko",
    "Kurdish (ku)": "ku",
    "Lak (lbe)": "lbe",
    "Latin (la)": "la",
    "Lezgian (lez)": "lez",
    "Lithuanian (lt)": "lt",
    "Latvian (lv)": "lv",
    "Magahi (mah)": "mah",
    "Maithili (mai)": "mai",
    "Maori (mi)": "mi",
    "Marathi (mr)": "mr",
    "Malay (ms)": "ms",
    "Maltese (mt)": "mt",
    "Mongolian (mn)": "mn",
    "Nagpuri (sck)": "sck",
    "Nepali (ne)": "ne",
    "Newari (new)": "new",
    "Norwegian (no)": "no",
    "Occitan (oc)": "oc",
    "Persian/Farsi (fa)": "fa",
    "Polish (pl)": "pl",
    "Portuguese (pt)": "pt",
    "Romanian (ro)": "ro",
    "Russian (ru)": "ru",
    "Serbian Cyrillic (rs_cyrillic)": "rs_cyrillic",
    "Serbian Latin (rs_latin)": "rs_latin",
    "Slovak (sk)": "sk",
    "Slovenian (sl)": "sl",
    "Spanish (es)": "es",
    "Swedish (sv)": "sv",
    "Swahili (sw)": "sw",
    "Tamil (ta)": "ta",
    "Tabassaran (tab)": "tab",
    "Thai (th)": "th",
    "Tagalog (tl)": "tl",
    "Turkish (tr)": "tr",
    "Ukrainian (uk)": "uk",
    "Urdu (ur)": "ur",
    "Uyghur (ug)": "ug",
    "Uzbek (uz)": "uz",
    "Vietnamese (vi)": "vi",
}

EASYOCR_LANGUAGE_CHOICES = list(EASYOCR_LANGUAGE_DISPLAY_TO_CODE.keys())
EASYOCR_DEFAULT_LANGUAGES = ["English (en)"]


# ============================================================
# Basic utilities
# ============================================================

def ensure_rgb(image):
    if image is None:
        return None

    image = np.asarray(image)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    return image[:, :, :3].copy()


def resize_image(image, scale):
    if image is None:
        return None

    scale = float(scale)

    if abs(scale - 1.0) < 1e-8:
        return image

    h, w = image.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA

    return cv2.resize(
        image,
        (new_w, new_h),
        interpolation=interpolation,
    )


def border_mean(binary_image):
    top = binary_image[0, :]
    bottom = binary_image[-1, :]
    left = binary_image[:, 0]
    right = binary_image[:, -1]

    border = np.concatenate([top, bottom, left, right])
    return float(np.mean(border))


def make_black_text_binary(gray, threshold_method):
    if threshold_method == "Adaptive Gaussian":
        block_size = 31

        if min(gray.shape[:2]) < 64:
            block_size = 15

        if block_size % 2 == 0:
            block_size += 1

        bw = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            11,
        )

    elif threshold_method == "None":
        bw = gray.copy()

    else:
        _, bw = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

    if threshold_method != "None" and border_mean(bw) < 127:
        bw = 255 - bw

    return bw


def apply_morphology(bw, morph_mode):
    if morph_mode == "None":
        return bw

    kernel = np.ones((2, 2), np.uint8)
    fg = 255 - bw  # text = 255, background = 0

    if morph_mode == "Open":
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

    elif morph_mode == "Close":
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    elif morph_mode == "Dilate text":
        fg = cv2.dilate(fg, kernel, iterations=1)

    elif morph_mode == "Erode text":
        fg = cv2.erode(fg, kernel, iterations=1)

    return 255 - fg


def preprocess_image(
    image,
    scale,
    denoise,
    threshold_method,
    morph_mode,
):
    rgb = ensure_rgb(image)

    if rgb is None:
        return None, None, None, None, None, None

    rgb = resize_image(rgb, scale)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if denoise:
        gray = cv2.fastNlMeansDenoising(
            gray,
            None,
            h=10,
            templateWindowSize=7,
            searchWindowSize=21,
        )

    bw = make_black_text_binary(gray, threshold_method)
    bw = apply_morphology(bw, morph_mode)

    if threshold_method == "None":
        ocr_input = gray
        preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        _, fg = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
    else:
        ocr_input = bw
        preview = cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)
        fg = 255 - bw

    return rgb, gray, bw, fg, ocr_input, preview


def prepare_ocr_arrays(image):
    rgb = ensure_rgb(image)

    if rgb is None:
        return None, None, None, None

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bw = make_black_text_binary(gray, "Otsu")
    fg = 255 - bw

    return rgb, gray, bw, fg


def run_preprocessing_preview(
    image,
    scale,
    denoise,
    threshold_method,
    morph_mode,
):
    if image is None:
        return None, None

    _, _, _, _, _, preview = preprocess_image(
        image=image,
        scale=scale,
        denoise=denoise,
        threshold_method=threshold_method,
        morph_mode=morph_mode,
    )

    return preview, preview


def clear_outputs(*args):
    return None, None, None, ""


# ============================================================
# Crop utilities for seven-segment OCR
# ============================================================

def normalize_crop_percent_values(x_min_pct, y_min_pct, x_max_pct, y_max_pct):
    x_min_pct = float(np.clip(x_min_pct, 0, 100))
    y_min_pct = float(np.clip(y_min_pct, 0, 100))
    x_max_pct = float(np.clip(x_max_pct, 0, 100))
    y_max_pct = float(np.clip(y_max_pct, 0, 100))

    x_min_pct, x_max_pct = sorted([x_min_pct, x_max_pct])
    y_min_pct, y_max_pct = sorted([y_min_pct, y_max_pct])

    if x_min_pct == x_max_pct:
        if x_max_pct >= 100:
            x_min_pct = 99.0
            x_max_pct = 100.0
        else:
            x_max_pct = min(100.0, x_min_pct + 1.0)

    if y_min_pct == y_max_pct:
        if y_max_pct >= 100:
            y_min_pct = 99.0
            y_max_pct = 100.0
        else:
            y_max_pct = min(100.0, y_min_pct + 1.0)

    return x_min_pct, y_min_pct, x_max_pct, y_max_pct


def get_crop_box_from_percent(image_shape, x_min_pct, y_min_pct, x_max_pct, y_max_pct):
    h, w = image_shape[:2]

    x_min_pct, y_min_pct, x_max_pct, y_max_pct = normalize_crop_percent_values(
        x_min_pct=x_min_pct,
        y_min_pct=y_min_pct,
        x_max_pct=x_max_pct,
        y_max_pct=y_max_pct,
    )

    x1 = int(round(w * x_min_pct / 100.0))
    y1 = int(round(h * y_min_pct / 100.0))
    x2 = int(round(w * x_max_pct / 100.0))
    y2 = int(round(h * y_max_pct / 100.0))

    x1 = int(np.clip(x1, 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    x2 = int(np.clip(x2, x1 + 1, w))
    y2 = int(np.clip(y2, y1 + 1, h))

    return x1, y1, x2, y2


def normalize_crop_sliders(crop_x_min, crop_y_min, crop_x_max, crop_y_max):
    x_min, y_min, x_max, y_max = normalize_crop_percent_values(
        x_min_pct=crop_x_min,
        y_min_pct=crop_y_min,
        x_max_pct=crop_x_max,
        y_max_pct=crop_y_max,
    )

    return x_min, y_min, x_max, y_max


def draw_crop_box(image, crop_box):
    annotated = image.copy()
    x1, y1, x2, y2 = crop_box

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        3,
    )

    return annotated


# ============================================================
# Template matching OCR without learning
# ============================================================

def get_charset(charset_mode):
    if charset_mode == "Digits only":
        return "0123456789"

    if charset_mode == "Digits + uppercase":
        return "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    return "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def normalize_character_crop(crop, output_size=64):
    ys, xs = np.where(crop > 0)

    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((output_size, output_size), dtype=np.uint8)

    x1, x2 = np.min(xs), np.max(xs)
    y1, y2 = np.min(ys), np.max(ys)

    crop = crop[y1:y2 + 1, x1:x2 + 1]

    h, w = crop.shape[:2]
    size = max(h, w)

    square = np.zeros((size, size), dtype=np.uint8)

    y_offset = (size - h) // 2
    x_offset = (size - w) // 2

    square[y_offset:y_offset + h, x_offset:x_offset + w] = crop

    square = cv2.resize(
        square,
        (output_size, output_size),
        interpolation=cv2.INTER_AREA,
    )

    _, square = cv2.threshold(square, 0, 255, cv2.THRESH_BINARY)

    return square


def normalized_vector(binary_image):
    vector = binary_image.astype(np.float32).reshape(-1)
    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        return vector

    return vector / norm


@functools.lru_cache(maxsize=16)
def generate_templates(charset):
    fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_PLAIN,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
    ]

    templates = []

    for char in charset:
        for font in fonts:
            for thickness in [1, 2]:
                canvas = np.zeros((96, 96), dtype=np.uint8)

                scale = 2.2

                for _ in range(20):
                    (tw, th), _ = cv2.getTextSize(
                        char,
                        font,
                        scale,
                        thickness,
                    )

                    if tw <= 72 and th <= 72:
                        break

                    scale *= 0.9

                x = (96 - tw) // 2
                y = (96 + th) // 2

                cv2.putText(
                    canvas,
                    char,
                    (x, y),
                    font,
                    scale,
                    255,
                    thickness,
                    cv2.LINE_AA,
                )

                _, canvas = cv2.threshold(
                    canvas,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                )

                template = normalize_character_crop(canvas, 64)
                templates.append(
                    {
                        "char": char,
                        "image": template,
                        "vector": normalized_vector(template),
                    }
                )

    return templates


def extract_character_boxes(fg, min_area):
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        fg,
        connectivity=8,
    )

    h_img, w_img = fg.shape[:2]
    boxes = []

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]

        if area < int(min_area):
            continue

        if w < 3 or h < 5:
            continue

        if area > 0.5 * h_img * w_img:
            continue

        if h > 0.95 * h_img and w > 0.95 * w_img:
            continue

        boxes.append((x, y, w, h, area))

    return boxes


def group_boxes_into_lines(boxes):
    if not boxes:
        return []

    heights = [box[3] for box in boxes]
    median_h = max(1.0, float(np.median(heights)))

    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)

    lines = []

    for box in boxes:
        cy = box[1] + box[3] / 2
        placed = False

        for line in lines:
            line_cy = np.mean([b[1] + b[3] / 2 for b in line])

            if abs(cy - line_cy) <= 0.7 * median_h:
                line.append(box)
                placed = True
                break

        if not placed:
            lines.append([box])

    lines = [sorted(line, key=lambda b: b[0]) for line in lines]
    lines = sorted(lines, key=lambda line: np.mean([b[1] for b in line]))

    return lines


def recognize_character(crop, templates):
    crop_norm = normalize_character_crop(crop, 64)
    crop_vector = normalized_vector(crop_norm)

    best_char = "?"
    best_score = -1.0

    for template in templates:
        score = float(np.dot(crop_vector, template["vector"]))

        if score > best_score:
            best_score = score
            best_char = template["char"]

    return best_char


def run_template_ocr(fg, rgb, charset_mode, min_area):
    charset = get_charset(charset_mode)
    templates = generate_templates(charset)

    boxes = extract_character_boxes(fg, min_area)
    lines = group_boxes_into_lines(boxes)

    annotated = rgb.copy()
    recognized_lines = []

    for line in lines:
        if not line:
            continue

        widths = [b[2] for b in line]
        median_w = max(1.0, float(np.median(widths)))

        text = ""
        last_x2 = None

        for box in line:
            x, y, w, h, _ = box

            if last_x2 is not None:
                gap = x - last_x2

                if gap > 1.3 * median_w:
                    text += " "

            crop = fg[y:y + h, x:x + w]
            char = recognize_character(crop, templates)

            text += char
            last_x2 = x + w

            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                (0, 200, 0),
                2,
            )

            cv2.putText(
                annotated,
                char,
                (x, max(0, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
                cv2.LINE_AA,
            )

        recognized_lines.append(text)

    output_text = "\n".join(recognized_lines).strip()

    return output_text, annotated


# ============================================================
# Seven-segment OCR without learning
# ============================================================

SEVEN_SEGMENT_MAP = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
}


def find_digit_regions_by_projection(fg):
    h, w = fg.shape[:2]

    binary = fg > 0
    col_sum = np.sum(binary, axis=0)

    active_threshold = max(2, int(0.02 * h))
    active = col_sum > active_threshold

    runs = []
    start = None

    for i, val in enumerate(active):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append((start, i - 1))
            start = None

    if start is not None:
        runs.append((start, w - 1))

    if not runs:
        return []

    max_gap = max(2, int(0.003 * w))
    merged = []

    for run in runs:
        if not merged:
            merged.append(run)
            continue

        prev_start, prev_end = merged[-1]
        cur_start, cur_end = run

        if cur_start - prev_end <= max_gap:
            merged[-1] = (prev_start, cur_end)
        else:
            merged.append(run)

    regions = []

    for x1, x2 in merged:
        roi = binary[:, x1:x2 + 1]
        rows = np.where(np.any(roi, axis=1))[0]

        if len(rows) == 0:
            continue

        y1 = int(rows[0])
        y2 = int(rows[-1])

        width = x2 - x1 + 1
        height = y2 - y1 + 1

        if width < 5 or height < 10:
            continue

        regions.append((x1, y1, width, height))

    return regions


def nearest_seven_segment_digit(bits):
    best_digit = "?"
    best_distance = 999

    for pattern, digit in SEVEN_SEGMENT_MAP.items():
        distance = sum(int(a != b) for a, b in zip(bits, pattern))

        if distance < best_distance:
            best_distance = distance
            best_digit = digit

    return best_digit, best_distance


def recognize_seven_segment_digit(roi, segment_threshold):
    roi = cv2.resize(roi, (100, 200), interpolation=cv2.INTER_NEAREST)

    segments = [
        (20, 0, 80, 22),
        (75, 20, 100, 95),
        (75, 105, 100, 180),
        (20, 178, 80, 200),
        (0, 105, 25, 180),
        (0, 20, 25, 95),
        (20, 88, 80, 112),
    ]

    bits = []

    for x1, y1, x2, y2 in segments:
        segment = roi[y1:y2, x1:x2]
        ratio = np.count_nonzero(segment) / max(1, segment.size)
        bits.append(1 if ratio >= float(segment_threshold) else 0)

    bits = tuple(bits)

    if bits in SEVEN_SEGMENT_MAP:
        return SEVEN_SEGMENT_MAP[bits]

    digit, distance = nearest_seven_segment_digit(bits)

    if distance > 2:
        return "?"

    return digit


def run_seven_segment_ocr(fg, rgb, segment_threshold):
    regions = find_digit_regions_by_projection(fg)

    annotated = rgb.copy()
    text = ""

    for region in regions:
        x, y, w, h = region
        roi = fg[y:y + h, x:x + w]

        digit = recognize_seven_segment_digit(
            roi,
            segment_threshold,
        )

        text += digit

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            (0, 180, 255),
            2,
        )

        cv2.putText(
            annotated,
            digit,
            (x, max(0, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return text, annotated


def run_seven_segment_ocr_with_optional_crop(
    fg,
    rgb,
    segment_threshold,
    use_crop,
    crop_x_min,
    crop_y_min,
    crop_x_max,
    crop_y_max,
):
    if not use_crop:
        return run_seven_segment_ocr(
            fg=fg,
            rgb=rgb,
            segment_threshold=segment_threshold,
        )

    crop_box = get_crop_box_from_percent(
        image_shape=rgb.shape,
        x_min_pct=crop_x_min,
        y_min_pct=crop_y_min,
        x_max_pct=crop_x_max,
        y_max_pct=crop_y_max,
    )

    x1, y1, x2, y2 = crop_box

    rgb_crop = rgb[y1:y2, x1:x2]
    fg_crop = fg[y1:y2, x1:x2]

    text, crop_annotated = run_seven_segment_ocr(
        fg=fg_crop,
        rgb=rgb_crop,
        segment_threshold=segment_threshold,
    )

    full_annotated = rgb.copy()
    full_annotated[y1:y2, x1:x2] = crop_annotated
    full_annotated = draw_crop_box(full_annotated, crop_box)

    return text, full_annotated


# ============================================================
# Tesseract OCR
# ============================================================

def run_tesseract_ocr(rgb, language, psm):
    if not TESSERACT_AVAILABLE:
        return "", rgb

    annotated = rgb.copy()

    try:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        config = f"--psm {int(psm)}"

        text = pytesseract.image_to_string(
            gray,
            lang=language,
            config=config,
        ).strip()

        data = pytesseract.image_to_data(
            gray,
            lang=language,
            config=config,
            output_type=pytesseract.Output.DICT,
        )

        for i in range(len(data.get("text", []))):
            word = data["text"][i].strip()

            if not word:
                continue

            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])

            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                (0, 180, 255),
                2,
            )

            cv2.putText(
                annotated,
                word[:12],
                (x, max(0, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1,
                cv2.LINE_AA,
            )

        return text, annotated

    except Exception:
        return "", annotated


# ============================================================
# EasyOCR
# ============================================================

_EASYOCR_READERS = {}


def normalize_easyocr_languages(selected_languages):
    if selected_languages is None:
        return ["en"]

    if isinstance(selected_languages, str):
        selected_languages = [selected_languages]

    languages = []

    for language in selected_languages:
        language = str(language).strip()

        if not language:
            continue

        if language in EASYOCR_LANGUAGE_DISPLAY_TO_CODE:
            languages.append(EASYOCR_LANGUAGE_DISPLAY_TO_CODE[language])
        elif "(" in language and ")" in language:
            languages.append(language.split("(")[-1].split(")")[0].strip())
        else:
            languages.append(language)

    return languages if languages else ["en"]


def get_easyocr_reader(language_text):
    languages = normalize_easyocr_languages(language_text)
    key = tuple(languages)

    if key not in _EASYOCR_READERS:
        _EASYOCR_READERS[key] = easyocr.Reader(
            languages,
            gpu=False,
        )

    return _EASYOCR_READERS[key]


def run_easyocr_ocr(rgb, language_text):
    if not EASYOCR_AVAILABLE:
        return "", rgb

    annotated = rgb.copy()

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reader = get_easyocr_reader(language_text)

        results = reader.readtext(
            rgb,
            detail=1,
            paragraph=False,
        )

        lines = []

        for item in results:
            box, text, _ = item
            lines.append(text)

            points = np.array(box, dtype=np.int32).reshape((-1, 1, 2))

            cv2.polylines(
                annotated,
                [points],
                isClosed=True,
                color=(0, 180, 255),
                thickness=2,
            )

            x = int(points[:, 0, 0].min())
            y = int(points[:, 0, 1].min())

            cv2.putText(
                annotated,
                text[:12],
                (x, max(0, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1,
                cv2.LINE_AA,
            )

        output_text = "\n".join(lines).strip()

        return output_text, annotated

    except Exception:
        return "", annotated


# ============================================================
# Main OCR functions
# ============================================================

def run_ocr_app(
    original_image,
    preprocessed_image,
    selected_method,
    charset_mode,
    min_area,
    seven_segment_threshold,
    seven_segment_use_crop,
    crop_x_min,
    crop_y_min,
    crop_x_max,
    crop_y_max,
    tesseract_languages,
    tesseract_psm,
    easyocr_languages,
):
    if original_image is None and preprocessed_image is None:
        return None, ""

    source_image = preprocessed_image if preprocessed_image is not None else original_image
    rgb, _, _, fg = prepare_ocr_arrays(source_image)

    if rgb is None:
        return None, ""

    if selected_method == "Template matching":
        text, analyzed_image = run_template_ocr(
            fg=fg,
            rgb=rgb,
            charset_mode=charset_mode,
            min_area=int(min_area),
        )

    elif selected_method == "Seven-segment digit OCR":
        text, analyzed_image = run_seven_segment_ocr_with_optional_crop(
            fg=fg,
            rgb=rgb,
            segment_threshold=float(seven_segment_threshold),
            use_crop=bool(seven_segment_use_crop),
            crop_x_min=crop_x_min,
            crop_y_min=crop_y_min,
            crop_x_max=crop_x_max,
            crop_y_max=crop_y_max,
        )

    elif selected_method == "Tesseract OCR":
        tesseract_language_code = build_tesseract_language_code(tesseract_languages)
        text, analyzed_image = run_tesseract_ocr(
            rgb=rgb,
            language=tesseract_language_code,
            psm=tesseract_psm,
        )

    elif selected_method == "EasyOCR":
        text, analyzed_image = run_easyocr_ocr(
            rgb=rgb,
            language_text=easyocr_languages,
        )

    else:
        return rgb, ""

    return analyzed_image, text

# ============================================================
# Streamlit utilities
# ============================================================

IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]
OCR_METHODS = [
    "Template matching",
    "Seven-segment digit OCR",
    "Tesseract OCR",
    "EasyOCR",
]


def configure_page() -> None:
    st.set_page_config(
        page_title="OCR",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        .block-container {
            max-width: 100%;
            padding-top: 3.10rem;
            padding-left: 1.35rem;
            padding-right: 1.35rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stTabs"] [role="tablist"] {
            margin-top: 0rem;
            gap: 0.35rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            padding-top: 0.45rem;
            padding-bottom: 0.45rem;
        }
        div[data-testid="stButton"] > button {
            border-radius: 0.30rem;
            min-height: 2.40rem;
            white-space: normal;
            text-align: center;
        }
        div[data-testid="stTextArea"] textarea {
            min-height: 530px;
            font-family: monospace;
        }
        h2 {
            text-align: center;
            border: 1px solid rgba(49, 51, 63, 0.20);
            border-radius: 0.30rem;
            padding: 0.55rem 0.75rem;
            margin-top: 0.25rem;
            margin-bottom: 1.00rem;
            background: rgba(49, 51, 63, 0.04);
        }
        .small-muted {
            color: #6b7280;
            font-size: 0.88rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_default_image_from_url(url: str):
    try:
        with urllib.request.urlopen(url, timeout=8) as response:
            data = response.read()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        return np.asarray(image)
    except Exception:
        return None


def uploaded_file_to_array(uploaded_file):
    if uploaded_file is None:
        return None

    image = Image.open(uploaded_file).convert("RGB")
    return np.asarray(image)


def get_input_image(uploaded_file):
    uploaded_image = uploaded_file_to_array(uploaded_file)
    if uploaded_image is not None:
        return uploaded_image

    return load_default_image_from_url(DEFAULT_IMAGE_URL)


def image_signature(image) -> str:
    if image is None:
        return "none"

    array = np.asarray(image)
    digest = hashlib.sha1(array.tobytes()).hexdigest()
    return f"{array.shape}-{array.dtype}-{digest}"


def init_session_state() -> None:
    defaults = {
        "preprocessed_image": None,
        "preprocess_signature": None,
        "analyzed_image": None,
        "detected_text": "",
        "detected_text_display": "",
        "doc_fr_title": DOC_FR_TITLES[0],
        "doc_en_title": DOC_EN_TITLES[0],
        "crop_x_min": 50,
        "crop_y_min": 35,
        "crop_x_max": 100,
        "crop_y_max": 75,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_preprocessing_and_outputs() -> None:
    st.session_state.preprocessed_image = None
    st.session_state.preprocess_signature = None
    st.session_state.analyzed_image = None
    st.session_state.detected_text = ""
    st.session_state.detected_text_display = ""


def clear_ocr_outputs() -> None:
    st.session_state.analyzed_image = None
    st.session_state.detected_text = ""
    st.session_state.detected_text_display = ""


def set_doc_section(state_key: str, title: str) -> None:
    st.session_state[state_key] = title


def normalize_crop_slider_states() -> None:
    x_min, y_min, x_max, y_max = normalize_crop_percent_values(
        st.session_state.crop_x_min,
        st.session_state.crop_y_min,
        st.session_state.crop_x_max,
        st.session_state.crop_y_max,
    )

    st.session_state.crop_x_min = int(round(x_min))
    st.session_state.crop_y_min = int(round(y_min))
    st.session_state.crop_x_max = int(round(x_max))
    st.session_state.crop_y_max = int(round(y_max))


def render_image_output(label: str, image) -> None:
    st.markdown(f"**{label}**")
    if image is None:
        st.empty()
    else:
        st.image(image, width="stretch")


def render_documentation_tab(titles, sections, state_key: str) -> None:
    left_col, right_col = st.columns([1, 3], gap="large")

    with left_col:
        for title in titles:
            is_active = st.session_state[state_key] == title
            st.button(
                title,
                key=f"{state_key}_{title}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=set_doc_section,
                args=(state_key, title),
            )

    with right_col:
        selected_title = st.session_state[state_key]
        st.markdown(sections[selected_title])


def render_app_tab() -> None:
    row1_col1, row1_col2, row1_col3 = st.columns([1, 1, 1], gap="large")

    with row1_col1:
        uploaded_file = st.file_uploader(
            "Input image",
            type=IMAGE_TYPES,
            key="image_input",
            on_change=clear_preprocessing_and_outputs,
        )
        input_image = get_input_image(uploaded_file)
        if input_image is not None:
            st.image(input_image, width="stretch")
        else:
            st.info("Upload an image to start OCR. The default online image could not be loaded.")

    with row1_col2:
        with st.container(border=True):
            st.markdown("#### Preprocessing")

            scale = st.slider(
                "Resize scale",
                min_value=0.5,
                max_value=3.0,
                value=1.0,
                step=0.25,
                key="resize_scale",
            )

            denoise = st.checkbox(
                "Denoise",
                value=False,
                key="denoise",
            )

            threshold_method = st.selectbox(
                "Thresholding",
                options=["None", "Otsu", "Adaptive Gaussian"],
                index=1,
                key="threshold_method",
            )

            morph_mode = st.selectbox(
                "Morphology",
                options=["None", "Open", "Close", "Dilate text", "Erode text"],
                index=0,
                key="morph_mode",
            )

            preprocess_clicked = st.button(
                "Preprocess image",
                type="primary",
                width="stretch",
            )

    current_preprocess_signature = (
        image_signature(input_image),
        float(scale),
        bool(denoise),
        str(threshold_method),
        str(morph_mode),
    )

    if (
        st.session_state.preprocess_signature is not None
        and st.session_state.preprocess_signature != current_preprocess_signature
    ):
        clear_preprocessing_and_outputs()

    if preprocess_clicked:
        preview, preprocessed_state = run_preprocessing_preview(
            image=input_image,
            scale=scale,
            denoise=denoise,
            threshold_method=threshold_method,
            morph_mode=morph_mode,
        )
        st.session_state.preprocessed_image = preprocessed_state
        st.session_state.preprocess_signature = current_preprocess_signature
        st.session_state.analyzed_image = None
        st.session_state.detected_text = ""

    with row1_col3:
        render_image_output(
            "Preprocessed image",
            st.session_state.preprocessed_image,
        )

    row2_col1, row2_col2, row2_col3 = st.columns([1, 1, 1], gap="large")

    with row2_col1:
        with st.container(border=True):
            st.markdown("#### OCR method and parameters")

            selected_method = st.radio(
                "OCR method",
                options=OCR_METHODS,
                index=0,
                key="selected_method",
                on_change=clear_ocr_outputs,
            )

            charset_mode = "Digits + uppercase"
            min_area = 35
            seven_segment_threshold = 0.20
            seven_segment_use_crop = True
            tesseract_languages = TESSERACT_DEFAULT_LANGUAGES
            tesseract_psm = 6
            easyocr_languages = EASYOCR_DEFAULT_LANGUAGES

            if selected_method == "Template matching":
                with st.container(border=True):
                    st.markdown("#### Template matching settings")
                    charset_mode = st.selectbox(
                        "Template character set",
                        options=[
                            "Digits only",
                            "Digits + uppercase",
                            "Digits + uppercase + lowercase",
                        ],
                        index=1,
                        key="charset_mode",
                    )
                    min_area = st.slider(
                        "Minimum connected-component area",
                        min_value=5,
                        max_value=5000,
                        value=35,
                        step=5,
                        key="min_area",
                    )

            elif selected_method == "Seven-segment digit OCR":
                with st.container(border=True):
                    st.markdown("#### Seven-segment digit OCR settings")
                    seven_segment_threshold = st.slider(
                        "Seven-segment activation threshold",
                        min_value=0.05,
                        max_value=0.70,
                        value=0.20,
                        step=0.05,
                        key="seven_segment_threshold",
                    )
                    seven_segment_use_crop = st.checkbox(
                        "Use crop region",
                        value=True,
                        key="seven_segment_use_crop",
                    )
                    st.slider(
                        "Crop x min (%)",
                        min_value=0,
                        max_value=100,
                        step=1,
                        key="crop_x_min",
                        on_change=normalize_crop_slider_states,
                    )
                    st.slider(
                        "Crop y min (%)",
                        min_value=0,
                        max_value=100,
                        step=1,
                        key="crop_y_min",
                        on_change=normalize_crop_slider_states,
                    )
                    st.slider(
                        "Crop x max (%)",
                        min_value=0,
                        max_value=100,
                        step=1,
                        key="crop_x_max",
                        on_change=normalize_crop_slider_states,
                    )
                    st.slider(
                        "Crop y max (%)",
                        min_value=0,
                        max_value=100,
                        step=1,
                        key="crop_y_max",
                        on_change=normalize_crop_slider_states,
                    )

            elif selected_method == "Tesseract OCR":
                with st.container(border=True):
                    st.markdown("#### Tesseract OCR settings")
                    tesseract_languages = st.multiselect(
                        "Tesseract languages",
                        options=TESSERACT_LANGUAGE_CHOICES,
                        default=TESSERACT_DEFAULT_LANGUAGES,
                        key="tesseract_languages",
                    )
                    tesseract_psm = st.selectbox(
                        "Tesseract PSM",
                        options=[3, 4, 6, 7, 8, 11, 13],
                        index=2,
                        key="tesseract_psm",
                    )

            elif selected_method == "EasyOCR":
                with st.container(border=True):
                    st.markdown("#### EasyOCR settings")
                    easyocr_languages = st.multiselect(
                        "EasyOCR languages",
                        options=EASYOCR_LANGUAGE_CHOICES,
                        default=EASYOCR_DEFAULT_LANGUAGES,
                        key="easyocr_languages",
                    )

            run_clicked = st.button(
                "Run OCR",
                type="primary",
                width="stretch",
            )

    if run_clicked:
        analyzed_image, detected_text = run_ocr_app(
            original_image=input_image,
            preprocessed_image=st.session_state.preprocessed_image,
            selected_method=selected_method,
            charset_mode=charset_mode,
            min_area=min_area,
            seven_segment_threshold=seven_segment_threshold,
            seven_segment_use_crop=seven_segment_use_crop,
            crop_x_min=st.session_state.crop_x_min,
            crop_y_min=st.session_state.crop_y_min,
            crop_x_max=st.session_state.crop_x_max,
            crop_y_max=st.session_state.crop_y_max,
            tesseract_languages=tesseract_languages,
            tesseract_psm=tesseract_psm,
            easyocr_languages=easyocr_languages,
        )
        st.session_state.analyzed_image = analyzed_image
        st.session_state.detected_text = detected_text
        st.session_state.detected_text_display = detected_text

    with row2_col2:
        render_image_output(
            "Analyzed image with detected boxes",
            st.session_state.analyzed_image,
        )

    with row2_col3:
        st.text_area(
            "Characters detected",
            height=560,
            key="detected_text_display",
        )


def main() -> None:
    configure_page()
    init_session_state()

    app_tab, doc_fr_tab, doc_en_tab = st.tabs([
        "App",
        "Documentation FR",
        "Documentation EN",
    ])

    with app_tab:
        render_app_tab()

    with doc_fr_tab:
        render_documentation_tab(
            DOC_FR_TITLES,
            DOC_FR_SECTIONS,
            "doc_fr_title",
        )

    with doc_en_tab:
        render_documentation_tab(
            DOC_EN_TITLES,
            DOC_EN_SECTIONS,
            "doc_en_title",
        )


if __name__ == "__main__":
    main()
