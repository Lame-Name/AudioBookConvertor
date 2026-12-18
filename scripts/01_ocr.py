#!/usr/bin/env python3
"""
01_ocr.py - OCR every PDF found in raw/ (step 1).

    python scripts/01_ocr.py                 # all PDFs in raw/
    python scripts/01_ocr.py one.pdf         # just raw/one.pdf
    python scripts/01_ocr.py --lang ron+eng  # bilingual books
    python scripts/01_ocr.py --double-pages  # 2 book pages per scanned sheet
    python scripts/01_ocr.py --pages 1-5     # only some pages (testing)
    python scripts/01_ocr.py --jobs 4        # 4 pages at once (default: auto)
    python scripts/01_ocr.py --redo          # throw away old results, start over

For raw/mybook.pdf it writes data/01_mybook/:
    pages/         one .json (text + coordinates) and one .jpg per page.
                   This is the checkpoint: stop with Ctrl+C any time and
                   re-run, finished pages are skipped.
    pages.json     all pages merged (what step 02 reads)
    book.txt       full plain text
    searchable.pdf the scans with a selectable/searchable text layer

Text is normalised on the way in (ş->ș, ţ->ț, ligatures, soft hyphens).
Blurry / low-confidence pages are flagged and listed at the end so you can
re-scan or hand-transcribe just those.
"""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pymupdf
import bp_common as bp

SETTINGS_KEYS = ("dpi", "lang", "double_pages", "deskew")


def check_settings(outdir, settings, redo):
    """Refuse to mix pages OCR'd with different settings in one folder."""
    meta_path = outdir / "meta.json"
    if redo and outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "pages").mkdir(exist_ok=True)
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        diff = [k for k in SETTINGS_KEYS if old.get(k) != settings[k]]
        if diff:
            print(f"This book was already OCR'd with different settings "
                  f"({', '.join(f'{k}: {old.get(k)} -> {settings[k]}' for k in diff)}).")
            print("Re-run with --redo to start over, or use the old settings.")
            return False
    bp.write_json_atomic(meta_path, settings, indent=1)
    return True


def ocr_one_pdf(pdf_path, args, jobs):
    outdir = bp.DATA / f"01_{pdf_path.stem}"
    settings = {"pdf": pdf_path.name, "dpi": args.dpi, "lang": args.lang,
                "double_pages": args.double_pages, "deskew": not args.no_deskew}
    if not check_settings(outdir, settings, args.redo):
        return False
    pages_dir = outdir / "pages"

    with pymupdf.open(pdf_path) as src:
        total = src.page_count
    print(f"\n### {pdf_path.name} ({total} pages) -> {outdir.name}/")

    todo = []
    for pno in bp.parse_pages(args.pages, total):
        if all(bp.part_done(pages_dir, pid)
               for pid in bp.part_ids(pno, args.double_pages)):
            continue
        todo.append({"pdf": str(pdf_path), "pno": pno, "pages_dir": str(pages_dir),
                     "dpi": args.dpi, "lang": args.lang,
                     "double": args.double_pages, "deskew": not args.no_deskew,
                     "blur_threshold": args.blur_threshold,
                     "conf_threshold": args.conf_threshold})
    selected = len(bp.parse_pages(args.pages, total))
    if selected - len(todo):
        print(f"{selected - len(todo)} page(s) already done, skipping them")

    failed = []
    if todo:
        t0 = time.time()
        if jobs > 1:
            os.environ["OMP_THREAD_LIMIT"] = "1"   # 1 thread per tesseract process
        try:
            if jobs > 1:
                pool = ProcessPoolExecutor(max_workers=jobs)
                results_iter = pool.map(bp.ocr_source_page, todo)
            else:
                pool = None
                results_iter = map(bp.ocr_source_page, todo)
            for n, results in enumerate(results_iter, 1):
                for r in results:
                    if "error" in r:
                        failed.append(r["pno"])
                        print(f"[page {r['pno']}] FAILED: {r['error']}", flush=True)
                        continue
                    tag = "  <-- CHECK (blurry/low conf)" if r["need_review"] else ""
                    if r["lines"] == 0:
                        tag += "  (no text found)"
                    print(f"[{r['pid']}/{total}] blur={r['blur']:7.0f} "
                          f"conf={r['conf']:5.1f} skew={r['skew']:+5.2f} "
                          f"lines={r['lines']}{tag}", flush=True)
                if n % 5 == 0 or n == len(todo):
                    per = (time.time() - t0) / n
                    print(f"    ... {n}/{len(todo)} done, "
                          f"~{per * (len(todo) - n) / 60:.1f} min left", flush=True)
        except KeyboardInterrupt:
            print("\nstopped - re-run the same command to continue where it left off")
            if pool:
                pool.shutdown(wait=False, cancel_futures=True)
            return False
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)

    # ---- merge everything done so far
    records = bp.load_page_files(pages_dir)
    if not records:
        print("no pages finished")
        return False
    order = sorted(records, key=bp.pid_sort_key)
    book = {"pdf": pdf_path.name, "dpi": args.dpi, "lang": args.lang,
            "double_pages": args.double_pages, "pages": records}
    bp.write_json_atomic(outdir / "pages.json", book, indent=1)

    with open(outdir / "book.txt", "w", encoding="utf-8") as f:
        for pid in order:
            f.write(f"\n\n===== [{pid}] =====\n")
            for line in records[pid]["lines"]:
                f.write(line["text"] + "\n")

    if not args.no_pdf:
        print("building searchable.pdf ...", flush=True)
        unicode_ok = bp.build_searchable_pdf(pages_dir, order,
                                             outdir / "searchable.pdf", args.dpi)
        if not unicode_ok:
            print("note: no Unicode font found, searchable.pdf text has no "
                  "diacritics (the book.txt / pages.json text is fine)")

    print("wrote pages.json, book.txt" + ("" if args.no_pdf else ", searchable.pdf"))
    flagged = [pid for pid in order if records[pid]["need_review"]]
    if flagged:
        print(f"{len(flagged)} page(s) flagged for review: {', '.join(flagged)}")
        print(f"(page images to look at are in {pages_dir})")
    if failed:
        print(f"{len(failed)} page(s) FAILED: {', '.join(map(str, failed))} "
              f"- re-run to retry them")
    return not failed


def main():
    ap = argparse.ArgumentParser(description="step 1: OCR PDFs from raw/")
    ap.add_argument("pdfs", nargs="*", help="specific file names from raw/ "
                                            "(default: all PDFs there)")
    ap.add_argument("--lang", default="ron",
                    help="tesseract language(s): ron, ron+eng, eng ...")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--double-pages", action="store_true",
                    help="each sheet holds 2 book pages, side by side")
    ap.add_argument("--pages", default=None, help="e.g. 1-5,9 (testing)")
    ap.add_argument("--jobs", type=int, default=0,
                    help="pages processed in parallel (0 = automatic)")
    ap.add_argument("--no-deskew", action="store_true",
                    help="don't straighten tilted pages")
    ap.add_argument("--no-pdf", action="store_true",
                    help="skip building searchable.pdf (faster)")
    ap.add_argument("--redo", action="store_true",
                    help="delete previous OCR results of these books first")
    ap.add_argument("--blur-threshold", type=float, default=100.0,
                    help="Laplacian variance below this = flag page (tune per book)")
    ap.add_argument("--conf-threshold", type=float, default=60.0)
    args = ap.parse_args()

    exe = bp.configure_tesseract()
    if not exe:
        print("Tesseract not found. Run: python scripts/00_setup.py")
        return 1
    missing = bp.missing_langs(args.lang)
    if missing:
        print(f"Language file(s) missing for tesseract: {', '.join(missing)}\n"
              f"Run: python scripts/00_setup.py --langs {' '.join(missing)}")
        return 1

    jobs = args.jobs or max(1, min(4, (os.cpu_count() or 2) // 2))

    if args.pdfs:
        targets = [bp.RAW / name for name in args.pdfs]
        for t in targets:
            if not t.exists():
                print(f"not found in raw/: {t.name}")
        targets = [t for t in targets if t.exists()]
        if not targets:
            return 1
    else:
        targets = sorted(bp.RAW.glob("*.pdf"))
        if not targets:
            print(f"no PDFs in {bp.RAW} - put a scanned book there first")
            return 1

    print(f"tesseract: {bp.tesseract_version()} | models: {bp.active_tessdata()} "
          f"| parallel pages: {jobs}")
    ok = True
    for pdf_path in targets:
        ok = ocr_one_pdf(pdf_path, args, jobs) and ok
    if ok:
        print("\nnext step: python scripts/02_paragraphs.py")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
