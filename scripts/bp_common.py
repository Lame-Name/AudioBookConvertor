"""bp_common - shared helpers used by every numbered step script.

Nothing here runs on its own; 00_setup.py, 01_ocr.py, ... import from here.

Project layout:
    raw/        scanned PDFs you want to convert
    data/       output of every step (01_<book>/pages.json)
    tessdata/   OCR language files downloaded by 00_setup.py (no admin needed)
    scripts/    these files
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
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
# existing text layer (born-digital PDFs, or scans that were already OCR'd)
# ====================================================================
def group_words(words):
    """(left, top, right, bottom, text, conf) words -> lines, top to bottom."""
    # Tall words set up the rows; dashes and small words ("a", "pe") have tiny
    # boxes, so they join whichever row they overlap most.
    rows = []       # [top, bottom, words]
    for w in sorted(words, key=lambda w: w[1] - w[3]):
        best, share = None, 0.5
        for row in rows:
            overlap = min(w[3], row[1]) - max(w[1], row[0])
            part = overlap / max(min(w[3] - w[1], row[1] - row[0]), 1)
            if part > share:
                best, share = row, part
        if best:
            best[2].append(w)
        else:
            rows.append([w[1], w[3], [w]])
    rows = [r[2] for r in sorted(rows, key=lambda r: r[0] + r[1])]

    out = []
    for row in rows:
        row.sort()
        out.append({
            "text": " ".join(w[4] for w in row),
            "left": round(min(w[0] for w in row)),
            "top": round(float(np.median([w[1] for w in row]))),
            "right": round(max(w[2] for w in row)),
            "bottom": round(float(np.median([w[3] for w in row]))),
            "conf": round(sum(w[5] for w in row) / len(row), 1), "block": 0, "par": 0,
        })
    return out


# ====================================================================
# Chrome's on-device OCR ("Screen AI"), through the third-party 'locro'
# ====================================================================
_chrome = None


def chrome_available():
    try:
        from locro._dll import find_screen_ai_dir
        find_screen_ai_dir()
        return True
    except Exception:
        return False


def is_slanted(words):
    """True if a line climbs or falls by more than a word's height."""
    big = [w for w in words if len(w[4]) > 2]
    if len(big) < 2:
        return False
    first, last = min(big), max(big)
    rise = abs((first[1] + first[3]) - (last[1] + last[3])) / 2
    run = (last[0] + last[2] - first[0] - first[2]) / 2
    height = min(first[3] - first[1], last[3] - last[1])
    return rise > 0.8 * height and rise > 0.08 * run


def fit_for_engine(img, limit):
    """Shrink an oversized gray page: trim white margins first, then scale.

    Returns (image, scale, x0, y0); page position = image position / scale + x0/y0.
    Pages already within the limit are returned untouched.
    """
    h, w = img.shape[:2]
    if max(h, w) <= limit:
        return img, 1.0, 0, 0
    ink = cv2.medianBlur(img, 3) < 160          # ignore single specks
    rows = np.flatnonzero(ink.sum(axis=1) > 2)
    cols = np.flatnonzero(ink.sum(axis=0) > 2)
    x0 = y0 = 0
    if rows.size and cols.size:
        pad = 40
        y0, x0 = max(int(rows[0]) - pad, 0), max(int(cols[0]) - pad, 0)
        img = img[y0:int(rows[-1]) + pad, x0:int(cols[-1]) + pad]
    h, w = img.shape[:2]
    scale = min(1.0, limit / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img, scale, x0, y0


def original_scan(doc, page):
    """The page's stored scan, if the page is exactly one full-page image."""
    images = page.get_images(full=True)
    if len(images) != 1 or page.rotation:
        return None
    rects = page.get_image_rects(images[0][0], transform=True)
    if len(rects) != 1:
        return None
    rect, m = rects[0]
    covers = all(abs(a - b) < 3 for a, b in zip(rect, page.rect))
    if not covers or m.a <= 0 or m.d <= 0 or m.b or m.c:   # flipped or turned
        return None
    raw = doc.extract_image(images[0][0])["image"]
    try:
        return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception:           # a format Pillow cannot read
        return None


try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None


def mixed_alphabets(word):
    kinds = {unicodedata.name(c, "?").split()[0] for c in word if c.isalpha()}
    return "LATIN" in kinds and bool(kinds & {"CYRILLIC", "GREEK"})


def plain(word):
    """Letters without punctuation, diacritics or alphabet differences."""
    word = word.lower().translate(str.maketrans("аеорсхуиіѕј", "aeopcxyuisj"))
    word = unicodedata.normalize("NFD", word)
    return "".join(c for c in word if c.isalnum())


def word_score(text, votes, lang):
    core = "".join(c for c in text if c.isalpha() or c == "-").lower()
    known = zipf_frequency(core, lang) if zipf_frequency and lang and core else 0
    return (not mixed_alphabets(text), known, votes)


def combine_passes(base, others, lang):
    """Vote word by word between several readings of the same page.

    Words are (left, top, right, bottom, text, conf). The first reading keeps
    the positions. A word is replaced only by a reading of the same letters
    (diacritics, alphabet, punctuation), or if the first one is an unknown word.
    Dashes that only another reading saw are added. Returns (words, changes).
    """
    def inside(w, box):
        x, y = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        return box[0] <= x <= box[2] and box[1] <= y <= box[3]

    out, changes = [], []
    for w in base:
        readings = [w[4]]
        for words in others:
            hits = [o for o in words if inside(o, w) and inside(w, o)]
            if len(hits) == 1:
                readings.append(hits[0][4])
        best = w[4]
        for cand in set(readings):
            new = word_score(cand, readings.count(cand), lang)
            old = word_score(best, readings.count(best), lang)
            same = plain(cand) == plain(w[4])
            unknown = word_score(w[4], 0, lang)[1] == 0 and new[1] > 3
            if (same or unknown) and new > old:
                best = cand
        if best != w[4]:
            changes.append(f"{w[4]} -> {best}")
        out.append(w[:4] + (best,) + w[5:])
    for words in others:
        for o in words:
            if o[4] in ("-", "–", "—") and not any(
                    min(o[2], w[2]) > max(o[0], w[0]) and
                    min(o[3], w[3]) > max(o[1], w[1]) for w in out):
                out.append(o)
                changes.append("added a dash")
    return out, changes


def chrome_read(img, trim):
    """One OCR pass: (words, slanted_lines) in the pixels of img."""
    global _chrome
    if _chrome is None:
        from locro import ScreenAI
        _chrome = ScreenAI()
    if trim:
        small, fit, x0, y0 = fit_for_engine(img, _chrome.max_image_dimension)
    else:                       # the wrapper shrinks it if needed
        small, fit, x0, y0 = img, 1.0, 0, 0
    page = _chrome.ocr_pil_image(Image.fromarray(small))
    scale = small.shape[1] / page.width / fit
    words, slanted = [], []
    for block in page.blocks:
        for line in block.lines:
            found = []
            for w in line.words:
                box, text = w.bounding_box, normalize_text(w.text).strip()
                if box is None or not text:
                    continue
                conf = 100.0 if w.confidence is None else w.confidence
                if conf <= 1.0:
                    conf *= 100
                found.append((box.x * scale + x0, box.y * scale + y0,
                              (box.x + box.width) * scale + x0,
                              (box.y + box.height) * scale + y0, text, conf))
            if is_slanted(found):
                slanted.append(found)
            else:
                words += found
    return words, slanted


def chrome_ocr_image(img, trim=True, extra=(), lang=None, changes=None):
    """Like ocr_image(): (lines, mean_conf, min_line_conf)."""
    words, slanted = chrome_read(img, trim)
    others = []
    for other, other_trim in extra:     # same page, prepared differently
        w2, s2 = chrome_read(other, other_trim)
        fx = img.shape[1] / other.shape[1]
        fy = img.shape[0] / other.shape[0]
        others.append([(w[0] * fx, w[1] * fy, w[2] * fx, w[3] * fy) + w[4:]
                       for w in w2 + [x for line in s2 for x in line]])
    if others:
        words, found = combine_passes(words, others, lang)
        if changes is not None:
            changes.extend(found)
    lines = group_words(words)
    for found in slanted:
        lines.append({
            "text": " ".join(w[4] for w in found),
            "left": round(min(w[0] for w in found)),
            "top": round(min(w[1] for w in found)),
            "right": round(max(w[2] for w in found)),
            "bottom": round(max(w[3] for w in found)),
            "conf": round(sum(w[5] for w in found) / len(found), 1),
            "block": 0, "par": 0})
        words += found
    lines.sort(key=lambda l: l["top"] + l["bottom"])
    if not lines:
        return [], 0.0, 0.0
    return (lines, sum(w[5] for w in words) / len(words),
            min(l["conf"] for l in lines))


def text_layer_lines(page, dpi):
    """Selectable text as lines like ocr_image()'s, or a string saying why not."""
    scale = dpi / 72.0
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        if text.endswith("\u00ad"):        # soft hyphen marking a line break
            text = text[:-1] + "-"
        text = normalize_text(text).strip()
        if not text:
            continue
        r = pymupdf.Rect(x0, y0, x1, y1) * page.rotation_matrix
        words.append((r.x0 * scale, r.y0 * scale, r.x1 * scale, r.y1 * scale, text))

    # sanity check: enough text, mostly real characters
    joined = "".join(w[4] for w in words)
    if len(joined) < 3:
        return "no selectable text in the file"
    bad = sum(c == "\ufffd" or not c.isprintable() for c in joined)
    letters = sum(c.isalnum() for c in joined)
    if bad > 0.02 * len(joined) or letters < 0.4 * len(joined):
        return f"selectable text is garbled: {joined[:40]!r}"

    return group_words([w + (100.0,) for w in words])


def text_layer_records(page, job):
    """Page record(s) from the text layer, or the reason the page needs OCR."""
    lines = text_layer_lines(page, job["dpi"])
    if isinstance(lines, str):
        return lines
    scale = job["dpi"] / 72.0
    width = round(page.rect.width * scale)
    height = round(page.rect.height * scale)
    if job["double"]:
        x = find_gutter(render_page(page, 100)) * job["dpi"] / 100
        parts = [(x, [l for l in lines if l["left"] < x]),
                 (width - x, [l for l in lines if l["left"] >= x])]
        # a line reaching across the gutter cannot be split reliably
        if any(l["right"] > x + 0.03 * width for l in parts[0][1]):
            return "a text line crosses the middle of a double page"
        for l in parts[1][1]:
            l["left"] -= round(x)
            l["right"] -= round(x)
    else:
        parts = [(width, lines)]
    return [{
        "pid": pid, "source_page": job["pno"], "source": "text",
        "width": round(w), "height": height, "blur": 0.0, "conf": 100.0,
        "min_conf": 100.0, "low_conf_lines": 0, "skew": 0.0,
        "status": "ok" if part else "blank", "lines": part,
    } for pid, (w, part) in zip(part_ids(job["pno"], job["double"]), parts)]


# ====================================================================
# keep a double-clicked window open
# ====================================================================
def run_script(main):
    """Run a step, say how it ended, and wait for Enter before closing."""
    code = 1
    try:
        code = main() or 0
    except KeyboardInterrupt:
        print("\nstopped.")
    except SystemExit as e:          # argparse --help or bad arguments
        code = e.code
    except Exception:
        traceback.print_exc()
    print("\n=== DONE ===" if code == 0 else
          "\n=== FINISHED WITH PROBLEMS (see above) ===")
    if sys.stdin and sys.stdin.isatty():
        try:
            input("Press Enter to close...")
        except (EOFError, KeyboardInterrupt):
            pass
    sys.exit(code)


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
        why = "--force-ocr"
        if not job.get("force_ocr"):
            found = text_layer_records(doc[pno - 1], job)
            if not isinstance(found, str):
                return {"pno": pno, "records": found}
            why = found
        img = render_page(doc[pno - 1], job["dpi"])
        subs = list(split_double(img)) if job["double"] else [img]

        records = []
        for pid, sub in zip(part_ids(pno, job["double"]), subs):
            if job.get("engine") == "chrome":   # copes with slant by itself
                skew = 0.0
                extra, changes = [], []
                if not job["double"]:
                    page = doc[pno - 1]
                    for dpi in (150, 250):
                        pix = page.get_pixmap(dpi=dpi, alpha=False,
                                              colorspace=pymupdf.csRGB)
                        extra.append((np.array(Image.frombytes(
                            "RGB", (pix.width, pix.height), pix.samples)), False))
                    scan = original_scan(doc, page)
                    if scan is not None:
                        extra.append((scan, False))
                lang = {"ron": "ro", "eng": "en", "dan": "da", "deu": "de",
                        "fra": "fr"}.get(job["lang"].split("+")[0])
                lines, conf, min_conf = chrome_ocr_image(
                    sub, extra=extra, lang=lang, changes=changes)
                if changes:
                    print(f"  page {pno}: passes disagreed, chose: "
                          + ", ".join(changes), flush=True)
            else:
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
                "source": "ocr",
                "why_ocr": why,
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