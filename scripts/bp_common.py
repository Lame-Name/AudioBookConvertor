"""bp_common - shared helpers used by every numbered step script.

Nothing here runs on its own; 00_setup.py, 01_ocr.py, ... import from here.

Project layout:
    raw/        scanned PDFs you want to convert
    data/       output of every step (01_<book>/, 02_<book>/, ...)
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
    "ã": "ă", "Ã": "Ă",            # never valid in Romanian, a common OCR slip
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
# rendering and image handling
# ====================================================================
def render_page(page, dpi):
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom),
                          colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def blur_score(img):
    """Variance of the Laplacian: high = sharp, low = blurry."""
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def _ink_mask_small(img, max_side=1000):
    h, w = img.shape
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw, s


def find_gutter(img):
    """x position of the split between two book pages on one sheet.

    Looks for the emptiest vertical strip in the middle 20% of the sheet
    (more robust than cutting at exactly w // 2 when the scan is off-centre).
    """
    h, w = img.shape
    bw, s = _ink_mask_small(img, max_side=1200)
    sw = bw.shape[1]
    proj = (bw > 0).sum(axis=0).astype(np.float64)
    k = max(3, sw // 100)
    smooth = np.convolve(proj, np.ones(k) / k, mode="same")
    lo, hi = int(sw * 0.4), int(sw * 0.6)
    seg = smooth[lo:hi]
    if seg.size == 0:
        return w // 2
    floor = seg.min() + 0.02 * max(smooth.max(), 1.0)
    cand = np.where(seg <= floor)[0]
    mid = len(seg) / 2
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
    # only trust it if it clearly beats "no rotation"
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
# OCR
# ====================================================================
def ocr_image(img, lang, dpi=300):
    """OCR one grayscale image -> (lines, mean_word_confidence).

    Each line: text, left/top/right/bottom/height (pixels), conf, block, par,
    and words = [[text, l, t, r, b, conf], ...]. Lines keep tesseract's own
    reading order (block by block), which matters for multi-column pages.
    All text is run through normalize_text() (ş->ș, ţ->ț ...).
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
        L = lines.setdefault(key, {"words": [], "left": 10**9, "top": 10**9,
                                   "right": 0, "bottom": 0, "block": key[0],
                                   "par": key[1]})
        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])
        L["words"].append([text, x, y, x + w, y + h, round(conf, 1)])
        L["left"] = min(L["left"], x)
        L["top"] = min(L["top"], y)
        L["right"] = max(L["right"], x + w)
        L["bottom"] = max(L["bottom"], y + h)
        all_confs.append(conf)

    out = []
    for L in lines.values():          # insertion order == tesseract reading order
        wc = [w[5] for w in L["words"]]
        out.append({
            "text": " ".join(w[0] for w in L["words"]),
            "left": L["left"], "top": L["top"],
            "right": L["right"], "bottom": L["bottom"],
            "height": L["bottom"] - L["top"],
            "conf": round(sum(wc) / len(wc), 1),
            "block": L["block"], "par": L["par"],
            "words": L["words"],
        })
    return out, (float(np.mean(all_confs)) if all_confs else 0.0)


# ====================================================================
# page files (one json + one jpg per page part: resume-safe and fast)
# ====================================================================
def pid_sort_key(pid):
    """Sort '2a' before '2b', and page 2 before page 10."""
    return (int("".join(c for c in pid if c.isdigit())), pid)


def pid_stem(pid):
    """'7' -> '0007', '12a' -> '0012a' (file name stem)."""
    digits = "".join(c for c in pid if c.isdigit())
    return f"{int(digits):04d}{pid[len(digits):]}"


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


def write_json_atomic(path, obj, indent=None):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent),
                   encoding="utf-8")
    tmp.replace(path)


_DOCS = {}


def _open_pdf(path):
    path = str(path)
    if path not in _DOCS:
        _DOCS[path] = pymupdf.open(path)
    return _DOCS[path]


def ocr_source_page(job):
    """Worker: one PDF page -> page file(s). Runs in the main or a child process.

    job keys: pdf, pno, pages_dir, dpi, lang, double, deskew,
              blur_threshold, conf_threshold
    Returns a list of per-part summaries, or [{'pno':..,'error':..}].
    """
    pno = job["pno"]
    try:
        configure_tesseract()
        doc = _open_pdf(job["pdf"])
        img = render_page(doc[pno - 1], job["dpi"])
        if job["double"]:
            subs = list(split_double(img))
        else:
            subs = [img]
        pages_dir = Path(job["pages_dir"])
        results = []
        for pid, sub in zip(part_ids(pno, job["double"]), subs):
            blur = blur_score(sub)
            skew = estimate_skew(sub) if job["deskew"] else 0.0
            sub = rotate_page(sub, skew)
            lines, conf = ocr_image(sub, job["lang"], job["dpi"])
            need_review = (blur < job["blur_threshold"]
                           or conf < job["conf_threshold"])
            h, w = sub.shape
            stem = pid_stem(pid)
            ok, jpg = cv2.imencode(".jpg", sub, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("could not encode page image")
            (pages_dir / f"{stem}.jpg").write_bytes(jpg.tobytes())
            rec = {"pid": pid, "source_page": pno, "width": w, "height": h,
                   "blur": round(blur, 1), "conf": round(conf, 1),
                   "skew": round(skew, 2), "need_review": need_review,
                   "lines": lines}
            write_json_atomic(pages_dir / f"{stem}.json", rec)   # done-marker
            results.append({"pid": pid, "blur": blur, "conf": conf,
                            "lines": len(lines), "skew": skew,
                            "need_review": need_review})
        return results
    except Exception as e:          # keep the batch going, report at the end
        return [{"pno": pno, "error": f"{type(e).__name__}: {e}"}]


def part_done(pages_dir, pid):
    stem = pid_stem(pid)
    return (Path(pages_dir) / f"{stem}.json").exists() and \
           (Path(pages_dir) / f"{stem}.jpg").exists()


def load_page_files(pages_dir):
    """All finished page records, as {pid: record}."""
    out = {}
    for p in Path(pages_dir).glob("*.json"):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            out[rec["pid"]] = rec
        except (ValueError, KeyError):
            pass          # half-written / corrupt file: will be redone
    return out


# ====================================================================
# searchable pdf
# ====================================================================
_FONT_CANDIDATES = [
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arial.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeui.ttf"),
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
]


def find_unicode_font():
    """A TTF that has ă â î ș ț, or None."""
    for c in _FONT_CANDIDATES:
        if os.path.exists(c):
            return c
    return None


def _strip_diacritics(text):
    nfd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfd if not unicodedata.combining(c))


def build_searchable_pdf(pages_dir, pids, out_pdf, dpi):
    """Scan images + invisible (searchable) OCR text, built from page files."""
    scale = 72.0 / dpi
    font_path = find_unicode_font()
    doc = pymupdf.open()
    for pid in pids:
        stem = pid_stem(pid)
        rec = json.loads((Path(pages_dir) / f"{stem}.json").read_text(encoding="utf-8"))
        jpg = (Path(pages_dir) / f"{stem}.jpg").read_bytes()
        page = doc.new_page(width=rec["width"] * scale, height=rec["height"] * scale)
        page.insert_image(page.rect, stream=jpg)
        if font_path:
            # inserted per page; garbage=4 on save merges the identical copies
            page.insert_font(fontname="uni", fontfile=font_path)
            fname = "uni"
        else:
            fname = "helv"
        for line in rec["lines"]:
            h = line["bottom"] - line["top"]
            fontsize = max(4.0, h * scale * 0.8)
            text = line["text"] if font_path else _strip_diacritics(line["text"])
            point = pymupdf.Point(line["left"] * scale,
                                  (line["bottom"] - 0.2 * h) * scale)
            try:
                page.insert_text(point, text, fontsize=fontsize,
                                 fontname=fname, render_mode=3)
            except Exception:
                page.insert_text(point, _strip_diacritics(text).encode(
                    "latin-1", "replace").decode("latin-1"),
                    fontsize=fontsize, fontname="helv", render_mode=3)
    doc.save(str(out_pdf), deflate=True, garbage=4)
    doc.close()
    return font_path is not None
