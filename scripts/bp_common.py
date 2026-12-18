"""bp_common - shared helpers used by every numbered step script.

Nothing here runs on its own; 00_setup.py, 01_ocr.py, ... import from here.
"""
import os
import shutil
from pathlib import Path

import pymupdf
import cv2
import numpy as np
import pytesseract
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent   # the project folder
RAW = ROOT / "raw"
DATA = ROOT / "data"

TESS_CONFIG = "--oem 1 --psm 3"  # LSTM engine, automatic page segmentation


# ---------------------------------------------------------------- tesseract
# Tesseract often isn't on PATH after a Windows install. Find the exe on
# disk and hand pytesseract the full path - PATH configuration not needed.

TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe",
    r"%LOCALAPPDATA%\Microsoft\WinGet\Links\tesseract.exe",
    r"C:\ProgramData\chocolatey\bin\tesseract.exe",
    r"%USERPROFILE%\scoop\shims\tesseract.exe",
]


def _search_for_exe(bases, name="tesseract.exe", max_depth=3):
    for base in bases:
        base = Path(os.path.expandvars(base))
        if not base.is_dir():
            continue
        stack = [(base, 0)]
        while stack:
            d, lvl = stack.pop()
            hit = d / name
            if hit.exists():
                return hit
            if lvl < max_depth:
                try:
                    for sub in d.iterdir():
                        if sub.is_dir() and not sub.is_symlink():
                            stack.append((sub, lvl + 1))
                except (PermissionError, OSError):
                    pass
    return None


def find_tesseract():
    """Full path to the tesseract executable, or None."""
    w = shutil.which("tesseract")
    if w:
        return Path(w)
    for c in TESSERACT_CANDIDATES:
        p = Path(os.path.expandvars(c))
        if p.exists():
            return p
    return _search_for_exe([
        r"C:\Program Files",
        r"C:\Program Files (x86)",
        r"%LOCALAPPDATA%\Programs",
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages",
    ])


def configure_tesseract():
    """Point pytesseract at the real exe. Returns the Path, or None."""
    exe = find_tesseract()
    if exe:
        pytesseract.pytesseract.tesseract_cmd = str(exe)
    return exe


def tessdata_dir():
    """Where tesseract keeps its language files (.../Tesseract-OCR/tessdata)."""
    exe = find_tesseract()
    if not exe:
        return None
    exe_dir = Path(exe).resolve().parent
    candidates = [exe_dir / "tessdata",
                  exe_dir / "share" / "tesseract-ocr" / "tessdata",
                  Path("/usr/share/tesseract-ocr/5/tessdata")]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


def have_lang(lang):
    td = tessdata_dir()
    return bool(td and (td / f"{lang}.traineddata").exists())


# ---------------------------------------------------------------- render

def render_page(page, dpi):
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom),
                          colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def blur_score(img):
    """Variance of the Laplacian: high = sharp, low = blurry."""
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


# ---------------------------------------------------------------- ocr

def group_lines(data):
    """Tesseract TSV word data -> line dicts with pixel bounding boxes."""
    lines = {}
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        try:
            conf = int(data["conf"][i])
        except (ValueError, TypeError):
            continue
        if not text or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        L = lines.setdefault(key, {"words": [], "left": 10**9, "top": 10**9,
                                   "right": 0, "bottom": 0, "conf_sum": 0.0,
                                   "conf_n": 0})
        x, y = data["left"][i], data["top"][i]
        w, h = data["width"][i], data["height"][i]
        L["words"].append(text)
        L["left"] = min(L["left"], x)
        L["top"] = min(L["top"], y)
        L["right"] = max(L["right"], x + w)
        L["bottom"] = max(L["bottom"], y + h)
        L["conf_sum"] += conf
        L["conf_n"] += 1
    out = []
    for L in sorted(lines.values(), key=lambda d: (d["top"], d["left"])):
        out.append({
            "text": " ".join(L["words"]),
            "left": L["left"], "top": L["top"],
            "right": L["right"], "bottom": L["bottom"],
            "indent": L["left"],  # paragraph detection (step 02) uses this
            "conf": L["conf_sum"] / max(L["conf_n"], 1),
        })
    return out


def ocr_image(img, lang):
    """OCR one image -> (lines, mean_confidence)."""
    pil = Image.fromarray(img)
    data = pytesseract.image_to_data(pil, lang=lang, config=TESS_CONFIG,
                                     output_type=pytesseract.Output.DICT)
    lines = group_lines(data)
    confs = [l["conf"] for l in lines]
    return lines, (float(np.mean(confs)) if confs else 0.0)


# ---------------------------------------------------------------- searchable pdf

def _insert_invisible_text(page, point, text, fontsize):
    """Invisible but selectable/searchable text, tolerating Romanian diacritics."""
    try:
        page.insert_text(point, text, fontsize=fontsize, fontname="helv",
                         render_mode=3)
    except Exception:  # helv lacks ș/ț -> try Windows Arial
        try:
            page.insert_text(point, text, fontsize=fontsize,
                             fontfile=r"C:\Windows\Fonts\arial.ttf",
                             render_mode=3)
        except Exception:
            safe = text.encode("latin-1", "replace").decode("latin-1")
            page.insert_text(point, safe, fontsize=fontsize, fontname="helv",
                             render_mode=3)


def build_searchable_pdf(parts, out_pdf, dpi):
    """parts: iterable of (grayscale image, lines) in reading order."""
    scale = 72.0 / dpi
    doc = pymupdf.open()
    for img, lines in parts:
        h, w = img.shape
        page = doc.new_page(width=w * scale, height=h * scale)
        pix = pymupdf.Pixmap(pymupdf.csGRAY, w, h, img.tobytes(), False)
        page.insert_image(page.rect, pixmap=pix)
        for line in lines:
            fontsize = max(4.0, (line["bottom"] - line["top"]) * scale * 0.85)
            _insert_invisible_text(page, pymupdf.Point(line["left"] * scale,
                                                       line["bottom"] * scale),
                                   line["text"], fontsize)
    doc.save(str(out_pdf), deflate=True)
    doc.close()


# ---------------------------------------------------------------- misc

def pid_sort_key(pid):
    """Sort '2a' before '2b', and page 2 before page 10."""
    return (int("".join(c for c in pid if c.isdigit())), pid)


def parse_pages(spec, total):
    if not spec:
        return list(range(1, total + 1))
    pages = set()
    for chunk in spec.split(","):
        if "-" in chunk:
            a, b = chunk.split("-")
            pages.update(range(int(a), int(b) + 1))
        else:
            pages.add(int(chunk))
    return sorted(p for p in pages if 1 <= p <= total)
