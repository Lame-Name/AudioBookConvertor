#!/usr/bin/env python3
"""
00_setup.py - prepare the project (step 0).

Run first, from anywhere:
    python scripts/00_setup.py                  # Romanian OCR model (default)
    python scripts/00_setup.py --langs ron eng  # bilingual books
    python scripts/00_setup.py --quality fast   # smaller/faster models
    python scripts/00_setup.py --force          # re-download language files

It will:
  1. create the raw/, data/ and tessdata/ folders if missing
  2. pip-install any missing OCR Python packages (kept lean for now)
  3. find Tesseract (PATH, Program Files, winget, chocolatey, scoop...)
     and try to install it with winget on Windows if missing
  4. download the OCR language files into the project's tessdata/ folder.
     Default is the "best" Romanian model; no admin rights needed.
  5. (optional) install locro and keep a copy of Chrome's Screen AI OCR

Re-run it any time; everything already in place is skipped.
"""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# import-name -> pip-name (keep lean: GUI & TTS packages belong to later steps)
PY_PACKAGES = {
    "pymupdf": "PyMuPDF",
    "pytesseract": "pytesseract",
    "cv2": "opencv-python-headless",
    "PIL": "pillow",
    "numpy": "numpy",
}

LANG_URL = "https://github.com/tesseract-ocr/tessdata_{quality}/raw/main/{lang}.traineddata"

# optional, unofficial wrapper for Chrome's OCR; pinned to a version we checked
LOCRO_URL = ("https://github.com/sergiocorreia/clv-locro/archive/"
             "9eaaa395d13b656a96874c973583690afa86da13.zip")

bp = None   # bp_common, imported only AFTER the packages are installed


def step(msg):
    print(f"\n=== {msg} ===")


def ensure_python_packages():
    missing = [pip for mod, pip in PY_PACKAGES.items()
               if importlib.util.find_spec(mod) is None]
    if not missing:
        print("all Python packages already installed")
        return True
    print(f"installing: {', '.join(missing)}")
    r = subprocess.run([sys.executable, "-m", "pip", "install",
                        "--disable-pip-version-check", *missing])
    if r.returncode != 0:
        print("pip install failed - fix the error above and re-run.")
        return False
    return True


def load_common():
    global bp
    import bp_common
    bp = bp_common


def ensure_folders():
    for folder in (bp.RAW, bp.DATA, bp.TESSDATA):
        folder.mkdir(parents=True, exist_ok=True)
    print(f"raw/      -> put your scanned PDFs here   ({bp.RAW})")
    print(f"data/     -> step outputs land here        ({bp.DATA})")
    print(f"tessdata/ -> OCR language files            ({bp.TESSDATA})")


def ensure_tesseract():
    exe = bp.find_tesseract()
    if exe:
        print(f"found tesseract: {exe}")
        print(f"version: {bp.tesseract_version()}")
        return True
    winget = shutil.which("winget")
    if winget and os.name == "nt":
        print("tesseract not found - trying to install it with winget...")
        subprocess.run([winget, "install", "-e", "--id", "UB-Mannheim.TesseractOCR",
                        "--accept-source-agreements", "--accept-package-agreements"])
        bp._tess_cache.clear()          # re-scan the disk right away
        exe = bp.find_tesseract()
        if exe:
            print(f"installed. found at: {exe}")
            return True
    print("Tesseract is not installed. Install it, then re-run this script:")
    print("  Windows: winget install -e --id UB-Mannheim.TesseractOCR")
    print("           or https://github.com/UB-Mannheim/tesseract/wiki")
    print("  Ubuntu:  sudo apt install tesseract-ocr")
    print("  macOS:   brew install tesseract")
    return False


def ensure_chrome_ocr():
    """Optional: a failure here is fine, step 1 falls back to Tesseract."""
    if sys.version_info < (3, 12):
        print("skipped: needs Python 3.12 or newer")
        return
    if importlib.util.find_spec("locro") is None:
        r = subprocess.run([sys.executable, "-m", "pip", "install",
                            "--disable-pip-version-check", LOCRO_URL])
        if r.returncode != 0:
            print("could not install locro - Tesseract will be used")
            return
        importlib.invalidate_caches()
    else:
        print("locro already installed")
    try:
        from locro._download import copy_from_chrome, find_local_model_dir
        saved = find_local_model_dir()
        if saved is None:
            saved = copy_from_chrome(None)     # our own copy, no downloading
        print(f"Screen AI copy saved in: {saved}")
    except Exception as e:
        print(f"could not copy Screen AI: {e}")
        print("open Chrome, go to chrome://components, find Screen AI,")
        print("click 'Check for update', then run this script again.")


def download(url, dest, tries=3):
    last = None
    for attempt in range(1, tries + 1):
        tmp = dest.with_suffix(".part")
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                got = 0
                while True:
                    chunk = r.read(128 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if total:
                        pct = got * 100 // total
                        print(f"\r  {got / 1_048_576:5.1f} / {total / 1_048_576:.1f} MB ({pct:3d}%)",
                              end="", flush=True)
                    else:
                        print(f"\r  {got / 1_048_576:5.1f} MB", end="", flush=True)
            print(f"  ({time.time() - t0:.1f}s)")
            if tmp.stat().st_size < 500_000:
                raise ValueError("downloaded file is suspiciously small")
            tmp.replace(dest)
            return None
        except Exception as e:
            print()
            last = e
            tmp.unlink(missing_ok=True)
            print(f"  attempt {attempt}/{tries} failed: {e}")
    return last


def ensure_languages(langs, quality, force):
    ok = True
    for lang in langs:
        dest = bp.TESSDATA / f"{lang}.traineddata"
        if dest.exists() and not force:
            print(f"{lang}: already in tessdata/ ({dest.stat().st_size // 1024} KB)")
            continue
        url = LANG_URL.format(quality=quality, lang=lang)
        print(f"{lang}: downloading ({quality} model) ...")
        err = download(url, dest)
        if err:
            ok = False
            print(f"{lang}: download failed. Download it manually:\n  {url}\n"
                  f"and put it in:\n  {bp.TESSDATA}")
        else:
            print(f"{lang}: done ({dest.stat().st_size // 1024} KB)")
    return ok


def main():
    ap = argparse.ArgumentParser(description="step 0: project setup")
    ap.add_argument("--langs", nargs="+", default=["ron"],
                    help="OCR languages to download (default: ron; add eng if needed)")
    ap.add_argument("--quality", choices=["best", "fast"], default="best")
    ap.add_argument("--force", action="store_true",
                    help="re-download language files")
    ap.add_argument("--no-pause", action="store_true")
    args = ap.parse_args()

    ok = True
    step("1. python packages")
    if ensure_python_packages():
        load_common()
        step("2. folders")
        ensure_folders()
        step("3. tesseract program")
        if ensure_tesseract():
            step("4. OCR language data")
            ok = ensure_languages(args.langs, args.quality, args.force)
            bp.configure_tesseract()
            # Verify specifically inside project tessdata/, not a fallback system folder
            missing = [l for l in args.langs
                       if not (bp.TESSDATA / f"{l}.traineddata").exists()]
            if missing:
                ok = False
                print(f"still missing in tessdata/: {', '.join(missing)}")
        else:
            ok = False
    else:
        ok = False

    if bp is not None:
        step("5. Chrome OCR (optional)")
        ensure_chrome_ocr()
    
    subprocess.run([sys.executable, "-m", "pip", "install", "wordfreq"])
   
    step("setup finished" if ok else "setup finished WITH PROBLEMS (see above)")
    if ok:
        print("next: put a scanned PDF in raw/, then run  python scripts/01_ocr.py")

    # keep a double-clicked console window open on Windows
    if os.name == "nt" and sys.stdin and sys.stdin.isatty() and not args.no_pause:
        input("\nPress Enter to close...")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())