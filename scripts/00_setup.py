#!/usr/bin/env python3
"""
00_setup.py - prepare the project (step 0).

Run first, from anywhere:
    python scripts/00_setup.py

It will:
  1. create the raw/ and data/ folders if missing
  2. pip-install any missing Python packages
  3. find the Tesseract OCR program - even if it is NOT on PATH, it searches
     the usual install folders (Program Files, winget, chocolatey, scoop)
  4. download the Romanian OCR language file (ron.traineddata) if missing

Re-run it any time; everything already in place is skipped.
"""
import importlib.util
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bp_common as bp

# import-name -> pip-name (these are Python packages, unlike Tesseract)
PY_PACKAGES = {
    "pymupdf": "PyMuPDF",
    "pytesseract": "pytesseract",
    "cv2": "opencv-python-headless",
    "PIL": "pillow",
    "numpy": "numpy",
}

# Romanian language data for Tesseract (~3 MB)
RON_URL = "https://github.com/tesseract-ocr/tessdata_fast/raw/main/ron.traineddata"


def step(msg):
    print(f"\n=== {msg} ===")


def ensure_folders():
    for folder in (bp.RAW, bp.DATA):
        folder.mkdir(exist_ok=True)
    print(f"raw/  -> put your scanned PDFs here   ({bp.RAW})")
    print(f"data/ -> step outputs land here        ({bp.DATA})")


def ensure_python_packages():
    missing = [pip for mod, pip in PY_PACKAGES.items()
               if importlib.util.find_spec(mod) is None]
    if not missing:
        print("all Python packages already installed")
        return
    print(f"installing: {', '.join(missing)}")
    subprocess.run([sys.executable, "-m", "pip", "install", *missing],
                   check=True)


def ensure_tesseract():
    exe = bp.find_tesseract()
    if exe:
        where = "PATH" if exe == Path(shutil.which("tesseract") or "") else "disk search"
        print(f"found tesseract: {exe}  (via {where})")
        return
    winget = shutil.which("winget")
    if winget:
        print("tesseract not found - trying to install it with winget...")
        subprocess.run([winget, "install", "-e",
                        "--id", "UB-Mannheim.TesseractOCR",
                        "--accept-source-agreements",
                        "--accept-package-agreements"])
        # no reboot needed: re-scan the disk right away
        exe = bp.find_tesseract()
        if exe:
            print(f"installed. found at: {exe}")
            return
    print("Tesseract is not installed.")
    print("  1) install it: https://github.com/UB-Mannheim/tesseract/wiki")
    print("     (or: winget install -e --id UB-Mannheim.TesseractOCR)")
    print("  2) re-run:     python scripts/00_setup.py")


def ensure_romanian():
    if not bp.find_tesseract():
        print("skipping Romanian data check (tesseract not found yet)")
        return
    if bp.have_lang("ron"):
        print("Romanian language data (ron) is in place")
        return
    td = bp.tessdata_dir()
    print(f"downloading Romanian OCR data to {td} ...")
    try:
        urllib.request.urlretrieve(RON_URL, td / "ron.traineddata")
        print("done - Romanian OCR ready")
    except PermissionError:
        print("permission denied writing to the tesseract folder.")
        print("re-run this script in a terminal opened as Administrator,")
        print("or download the file manually:")
        print(f"  {RON_URL}\n  -> put it in: {td}")
    except Exception as e:
        print(f"download failed: {e}")
        print(f"download this file manually:\n  {RON_URL}\n"
              f"and put it in:\n  {td}")


def main():
    step("0. folders")
    ensure_folders()
    step("1. python packages")
    ensure_python_packages()
    step("2. tesseract program")
    ensure_tesseract()
    step("3. romanian language data")
    ensure_romanian()
    step("setup finished")
    print("next: put a scanned PDF in raw/, then run  python scripts/01_ocr.py")


if __name__ == "__main__":
    main()

input()
