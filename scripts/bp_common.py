"""bp_common - shared helpers used by every numbered step script.

Nothing here runs on its own; 00_setup.py, 01_ocr.py, ... import from here.

Project layout:
    raw/        scanned PDFs you want to convert
    data/       output of every step (01_<book>/pages.json + book.txt)
    tessdata/   OCR language files downloaded by 00_setup.py (no admin needed)
    scripts/    these files
"""
import json
import os
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytesseract
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
DATA = ROOT / "data"
TESSDATA = ROOT / "tessdata"


# ====================================================================
# Romanian text normalisation
# ====================================================================
# Tesseract (and many fonts) emit the OLD cedilla letters ş ţ (U+015F/U+0163).
# Correct Romanian uses COMMA-BELOW ș ț (U+0219/U+021B). TTS engines, spell
# checkers and LLMs all treat them as different characters, so fix them here,
# at the source, and every later step sees clean text.
_TEXT_FIXES = str.maketrans({
    "ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț",
    "ã": "ă", "Ã": "Ă",            # Romanian only: common OCR slip for ă / Ă
    "\u00ad": "",                   # soft hyphen
    "\u00a0": " ", "\u2009": " ", "\u202f": " ",   # odd spaces
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
})


def normalize_text(text):
    """NFC + Romanian diacritics fix + ligatures. Safe to call repeatedly."""
    return unicodedata.normalize("NFC", text).translate(_TEXT_FIXES)


# ====================================================================
# tesseract discovery / configuration
# ====================================================================
TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe",
    r"%LOCALAPPDATA%\Microsoft\WinGet\Links\tesseract.exe",
    r"C:\ProgramData\chocolatey\bin\tesseract.exe",
    r"%USERPROFILE%\scoop\shims\tesseract.exe",
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
]

_tess_cache = {}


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
    """Full path to the tesseract executable, or None. (Result is cached.)"""
    if "exe" in _tess_cache:
        return _tess_cache["exe"]
    exe = None
    w = shutil.which("tesseract")
    if w:
        exe = Path(w)
    if exe is None:
        for c in TESSERACT_CANDIDATES:
            p = Path(os.path.expandvars(c))
            if p.exists():
                exe = p
                break
    if exe is None and os.name == "nt":
        exe = _search_for_exe([
            r"C:\Program Files", r"C:\Program Files (x86)",
            r"%LOCALAPPDATA%\Programs",
            r"%LOCALAPPDATA%\Microsoft\WinGet\Packages",
        ])
    _tess_cache["exe"] = exe
    return exe


def project_has_tessdata():
    return TESSDATA.is_dir() and any(TESSDATA.glob("*.traineddata"))


def configure_tesseract():
    """Point pytesseract at the real exe and at our own tessdata/ folder.

    Using a project-local tessdata/ means no admin rights are needed and we
    control the model quality (tessdata_best). Returns the exe Path or None.
    """
    exe = find_tesseract()
    if not exe:
        return None
    pytesseract.pytesseract.tesseract_cmd = str(exe)
    if project_has_tessdata():
        os.environ["TESSDATA_PREFIX"] = str(TESSDATA)
    return exe


def tesseract_version():
    exe = find_tesseract()
    if not exe:
        return None
    try:
        out = subprocess.run([str(exe), "--version"], capture_output=True,
                             text=True, timeout=30)
        return (out.stdout or out.stderr).splitlines()[0].strip()
    except Exception:
        return None


def system_tessdata_dir():
    """Ask tesseract itself where its own language files live."""
    exe = find_tesseract()
    if not exe:
        return None
    try:
        out = subprocess.run([str(exe), "--list-langs"], capture_output=True,
                             text=True, timeout=30)
        m = re.search(r'in "([^"]+)"', out.stdout + out.stderr)
        if m and Path(m.group(1)).is_dir():
            return Path(m.group(1))
    except Exception:
        pass
    exe_dir = Path(exe).resolve().parent
    for c in (exe_dir / "tessdata",
              exe_dir / "share" / "tesseract-ocr" / "tessdata",
              Path("/usr/share/tesseract-ocr/5/tessdata"),
              Path("/usr/share/tesseract-ocr/4.00/tessdata"),
              Path("/usr/share/tessdata")):
        if c.is_dir():
            return c
    return None


def active_tessdata():
    """The tessdata folder tesseract will really use after configure_tesseract()."""
    return TESSDATA if project_has_tessdata() else system_tessdata_dir()


def missing_langs(lang):
    """Parts of e.g. 'ron+eng' that have no .traineddata file."""
    td = active_tessdata()
    return [l for l in lang.split("+")
            if not (td and (td / f"{l}.traineddata").exists())]


def have_lang(lang):
    return not missing_langs(lang)


# ====================================================================
# rendering and image handling (NO sharpening/contrast sent to OCR)
# ====================================================================
def render_page(page, dpi):
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom),
                          colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def blur_score(img, lines=None, pad=4):
    """Laplacian variance measured over text lines (high = sharp, low = blurry).

    Measuring only inside detected line boxes makes short 3-line chapter-end
    pages score the same as full 35-line pages, instead of looking blurry
    just because most of the page is empty white margin.
    """
    if not lines:
        return 0.0
    h, w = img.shape
    mask = np.zeros((h, w), dtype=bool)
    for ln in lines:
        y0 = max(0, ln["top"] - pad)
        y1 = min(h, ln["bottom"] + pad)
        x0 = max(0, ln["left"] - pad)
        x1 = min(w, ln["right"] + pad)
        if y1 > y0 and x1 > x0:
            mask[y0:y1, x0:x1] = True
    if not mask.any():
        return 0.0
    lap = cv2.Laplacian(img, cv2.CV_64F)
    return float(lap[mask].var())


def _ink_mask_small(img, max_side=1000):
    h, w = img.shape
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw, s


def find_gutter(img):
    """x position of the split between two book pages on one sheet.

    Only analyzes a downscaled thumbnail (never modifies the OCR image).
    Uses horizontal edge energy instead of plain darkness so a smooth gray
    spine shadow in the middle of an open book is NOT mistaken for text ink.
    """
    h, w = img.shape
    s = min(1.0, 1200 / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    sh, sw = small.shape

    # Printed letters have sharp horizontal contrast (high |dI/dx|);
    # smooth binding shadows change slowly so their gradient stays near zero.
    grad_x = np.abs(cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3))
    y_lo, y_hi = int(sh * 0.08), int(sh * 0.92)   # ignore top/bottom scan borders
    proj = grad_x[y_lo:y_hi, :].mean(axis=0).astype(np.float64)

    k = max(5, sw // 80)
    smooth = np.convolve(proj, np.ones(k) / k, mode="same")
    lo, hi = int(sw * 0.40), int(sw * 0.60)
    seg = smooth[lo:hi]
    if seg.size == 0:
        return w // 2

    # Prefer the quietest strip closest to center when multiple columns tie.
    floor = seg.min() + 0.05 * max(float(smooth.max() - seg.min()), 1.0)
    cand = np.where(seg <= floor)[0]
    mid = len(seg) / 2.0
    best = cand[np.argmin(np.abs(cand - mid))]
    return int((lo + best) / s)


def split_double(img):
    x = find_gutter(img)
    return img[:, :x], img[:, x:]


def estimate_skew(img, limit=4.0):
    """Skew angle in degrees (projection-profile method, works on blurry scans).

    The returned angle is the rotation that straightens the page, so pass it
    straight to rotate_page().
    """
    bw, _ = _ink_mask_small(img)
    h, w = bw.shape
    center = (w / 2, h / 2)

    def score(angle):
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        r = cv2.warpAffine(bw, m, (w, h), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=1, dtype=np.float64)
        return float(np.var(np.diff(prof)))

    coarse = np.arange(-limit, limit + 0.01, 0.5)
    best = max(coarse, key=score)
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    best = max(fine, key=score)
    if score(best) < score(0.0) * 1.02:
        return 0.0
    return float(best)


def rotate_page(img, angle):
    if abs(angle) < 0.2:
        return img
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


# ====================================================================
# OCR (line-level output: keeps geometry for Step 02, drops word bloat)
# ====================================================================
def ocr_image(img, lang, dpi=300):
    """OCR one grayscale image -> (lines, mean_word_conf, min_line_conf).

    Each line keeps text, left/top/right/bottom, conf, block, par — enough
    for a local LLM step to strip corner titles/page numbers and target
    low-confidence lines, without storing bulky per-word boxes.
    """
    cfg = f"--oem 1 --psm 3 --dpi {int(dpi)}"
    data = pytesseract.image_to_data(Image.fromarray(img), lang=lang,
                                     config=cfg, timeout=300,
                                     output_type=pytesseract.Output.DICT)
    lines = {}
    all_confs = []
    for i in range(len(data["text"])):
        text = normalize_text(str(data["text"][i])).strip()
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            continue
        if not text or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        L = lines.setdefault(key, {"texts": [], "confs": [],
                                   "left": 10**9, "top": 10**9,
                                   "right": 0, "bottom": 0,
                                   "block": int(key[0]), "par": int(key[1])})
        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])
        L["texts"].append(text)
        L["confs"].append(conf)
        L["left"] = min(L["left"], x)
        L["top"] = min(L["top"], y)
        L["right"] = max(L["right"], x + w)
        L["bottom"] = max(L["bottom"], y + h)
        all_confs.append(conf)

    out = []
    for L in lines.values():          # insertion order == tesseract reading order
        out.append({
            "text": " ".join(L["texts"]),
            "left": L["left"], "top": L["top"],
            "right": L["right"], "bottom": L["bottom"],
            "conf": round(sum(L["confs"]) / len(L["confs"]), 1),
            "block": L["block"], "par": L["par"],
        })
    mean_conf = float(np.mean(all_confs)) if all_confs else 0.0
    min_line_conf = min((l["conf"] for l in out), default=0.0)
    return out, mean_conf, min_line_conf


# ====================================================================
# page helpers & atomic output
# ====================================================================
def pid_sort_key(pid):
    """Sort '2a' before '2b', and page 2 before page 10."""
    return (int("".join(c for c in pid if c.isdigit())), pid)


def parse_pages(spec, total):
    if not spec:
        return list(range(1, total + 1))
    pages = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if "-" in chunk:
            a, b = chunk.split("-")
            pages.update(range(int(a), int(b) + 1))
        elif chunk:
            pages.add(int(chunk))
    return sorted(p for p in pages if 1 <= p <= total)


def part_ids(pno, double):
    return [f"{pno}a", f"{pno}b"] if double else [str(pno)]


def write_text_atomic(path, text):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json_atomic(path, obj, indent=None):
    write_text_atomic(path, json.dumps(obj, ensure_ascii=False, indent=indent))


_DOCS = {}


def _open_pdf(path):
    path = str(path)
    if path not in _DOCS:
        _DOCS[path] = pymupdf.open(path)
    return _DOCS[path]


def ocr_source_page(job):
    """Worker: one PDF page -> compact page record(s) returned to 01_ocr.py.

    No files are written inside the worker; 01_ocr.py merges finished pages
    into the single pages.json checkpoint safely.
    """
    pno = job["pno"]
    try:
        if job.get("single_thread"):
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        configure_tesseract()
        doc = _open_pdf(job["pdf"])
        img = render_page(doc[pno - 1], job["dpi"])
        subs = list(split_double(img)) if job["double"] else [img]

        records = []
        for pid, sub in zip(part_ids(pno, job["double"]), subs):
            skew = estimate_skew(sub) if job["deskew"] else 0.0
            sub = rotate_page(sub, skew)
            lines, conf, min_conf = ocr_image(sub, job["lang"], job["dpi"])
            blur = blur_score(sub, lines)
            low_conf_lines = sum(1 for ln in lines if ln["conf"] < job["conf_threshold"])

            if not lines:
                status = "blank"
            elif blur < job["blur_threshold"] or conf < job["conf_threshold"]:
                status = "review"
            else:
                status = "ok"

            h, w = sub.shape
            records.append({
                "pid": pid,
                "source_page": pno,
                "width": w,
                "height": h,
                "blur": round(blur, 1),
                "conf": round(conf, 1),
                "min_conf": round(min_conf, 1),
                "low_conf_lines": low_conf_lines,
                "skew": round(skew, 2),
                "status": status,
                "lines": lines,
            })
        return {"pno": pno, "records": records}
    except Exception as e:          # keep the batch going, report at the end
        return {"pno": pno, "error": f"{type(e).__name__}: {e}"}