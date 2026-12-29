#!/usr/bin/env python3
"""
01_ocr.py - get the text of every PDF in raw/ (step 1).

Pages that already have selectable text are copied as they are; only pages
without usable text are OCR'd.

    python scripts/01_ocr.py                      # all PDFs in raw/
    python scripts/01_ocr.py one.pdf              # just raw/one.pdf
    python scripts/01_ocr.py --lang ron+eng       # bilingual books
    python scripts/01_ocr.py --double-pages       # 2 book pages per scanned sheet
    python scripts/01_ocr.py --pages 1-5          # only some pages (testing)
    python scripts/01_ocr.py --jobs 4             # 4 pages at once (default: auto)
    python scripts/01_ocr.py --save-every 10      # checkpoint pages.json frequency
    python scripts/01_ocr.py --redo-pages 12,15   # re-OCR just specific pages
    python scripts/01_ocr.py --redo               # wipe old output, start over
    python scripts/01_ocr.py --force-ocr          # ignore existing selectable text

For raw/mybook.pdf it writes ONE file inside data/01_mybook/:
    pages.json     settings + all pages (line text, coords, conf, blur, status).
                   Saved atomically every N pages and always on pause/Ctrl+C.

No screenshots, no individual JSON files, no meta.json, no searchable.pdf.
Press Ctrl+C once to pause cleanly (finishes the active page, saves, exits).
"""
import argparse
import json
import os
import shutil
import signal
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pymupdf
import bp_common as bp

SETTINGS_KEYS = ("dpi", "lang", "double_pages", "deskew", "force_ocr", "engine")


def load_or_init_book(pages_json, settings, redo):
    """Load existing pages.json or initialize a new one; verify matching settings."""
    if redo and pages_json.parent.exists():
        shutil.rmtree(pages_json.parent)
    pages_json.parent.mkdir(parents=True, exist_ok=True)

    if pages_json.exists():
        try:
            book = json.loads(pages_json.read_text(encoding="utf-8"))
        except ValueError:
            print(f"warning: {pages_json.name} is corrupted, starting fresh.")
            book = None
        if book:
            diff = [k for k in SETTINGS_KEYS if book.get(k) != settings[k]]
            if diff:
                print(f"This book was already OCR'd with different settings "
                      f"({', '.join(f'{k}: {book.get(k)} -> {settings[k]}' for k in diff)}).")
                print("Re-run with --redo to start over, or use the old settings.")
                return None
            book.setdefault("pages", {})
            return book

    return {**settings, "pages": {}}


def save_outputs(outdir, book):
    """Atomically write pages.json."""
    records = book["pages"]
    order = sorted(records, key=bp.pid_sort_key)
    ordered_book = {k: book[k] for k in ("pdf", *SETTINGS_KEYS)}
    ordered_book["pages"] = {pid: records[pid] for pid in order}
    bp.write_json_atomic(outdir / "pages.json", ordered_book, indent=1)

    #======== temporary: book.txt, only for reading the text ========
    chunks = []
    for pid in order:
        chunks.append(f"\n\n===== [{pid}] =====\n")
        for line in records[pid]["lines"]:
            chunks.append(line["text"] + "\n")
    bp.write_text_atomic(outdir / "book.txt", "".join(chunks))
    #======== end temporary =========================================


def _report_page(r, total, on_progress=None):
    tag = ""
    if r["status"] == "review":
        tag = f"  <-- REVIEW ({r['low_conf_lines']} low-conf lines)"
    elif r["status"] == "blank":
        tag = "  (blank)"
    if r.get("source") == "text":
        print(f"[{r['pid']}/{total}] existing text, lines={len(r['lines'])}",
              flush=True)
        if on_progress:
            on_progress({"type": "page", "record": r, "total": total})
        return
    if r.get("why_ocr"):
        print(f"[{r['pid']}/{total}] using OCR because: {r['why_ocr']}", flush=True)
    msg = (f"[{r['pid']}/{total}] blur={r['blur']:7.0f} "
           f"conf={r['conf']:5.1f} min={r['min_conf']:5.1f} "
           f"skew={r['skew']:+5.2f} lines={len(r['lines'])}{tag}")
    print(msg, flush=True)
    if on_progress:
        on_progress({"type": "page", "record": r, "total": total})


def ocr_pdf(
    pdf_path,
    *,
    lang="ron",
    dpi=300,
    double_pages=False,
    deskew=True,
    force_ocr=False,
    engine="auto",
    pages_spec=None,
    jobs=1,
    save_every=10,
    redo=False,
    redo_pages=None,
    blur_threshold=100.0,
    conf_threshold=60.0,
    stop_event=None,
    on_progress=None,
):
    """Core OCR routine. Callable from CLI or a future GUI (Tkinter/CustomTkinter/PySide6).

    Setting stop_event cooperatively pauses after the currently active page(s)
    finish, saves pages.json cleanly, and returns False.
    """
    pdf_path = Path(pdf_path)
    outdir = bp.DATA / f"01_{pdf_path.stem}"
    if engine == "auto":
        engine = "chrome" if bp.chrome_available() else "tesseract"
    if engine == "chrome":
        jobs = 1            # one copy of the models is enough
    print(f"OCR engine: {engine}")
    settings = {
        "pdf": pdf_path.name,
        "dpi": dpi,
        "lang": lang,
        "double_pages": double_pages,
        "deskew": deskew,
        "force_ocr": force_ocr,
        "engine": engine,
    }
    book = load_or_init_book(outdir / "pages.json", settings, redo)
    if book is None:
        return False

    with pymupdf.open(pdf_path) as src:
        total = src.page_count
    print(f"\n### {pdf_path.name} ({total} pages) -> {outdir.name}/")

    selected = bp.parse_pages(pages_spec, total)
    if redo_pages:
        drop_set = set(bp.parse_pages(redo_pages, total))
        removed = 0
        for pno in drop_set:
            for pid in bp.part_ids(pno, double_pages):
                if book["pages"].pop(pid, None) is not None:
                    removed += 1
        if removed:
            print(f"cleared {removed} page part(s) for re-OCR")

    todo = []
    for pno in selected:
        if all(pid in book["pages"] for pid in bp.part_ids(pno, double_pages)):
            continue
        todo.append({
            "pdf": str(pdf_path),
            "pno": pno,
            "dpi": dpi,
            "lang": lang,
            "double": double_pages,
            "deskew": deskew,
            "force_ocr": force_ocr,
            "engine": engine,
            "blur_threshold": blur_threshold,
            "conf_threshold": conf_threshold,
            "single_thread": jobs > 1,
        })

    skipped = len(selected) - len(todo)
    if skipped:
        print(f"{skipped} page(s) already in pages.json, skipping them")

    failed = []
    paused = False
    dirty_since_save = 0

    if todo:
        t0 = time.time()
        done_count = 0
        if jobs > 1:
            os.environ["OMP_THREAD_LIMIT"] = "1"

        def handle_result(res):
            nonlocal done_count, dirty_since_save
            done_count += 1
            if "error" in res:
                failed.append(res["pno"])
                print(f"[page {res['pno']}] FAILED: {res['error']}", flush=True)
                return
            for r in res["records"]:
                book["pages"][r["pid"]] = r
                dirty_since_save += 1
                _report_page(r, total, on_progress)
            if dirty_since_save >= save_every or done_count == len(todo):
                save_outputs(outdir, book)
                dirty_since_save = 0
            if done_count % 5 == 0 or done_count == len(todo):
                per = (time.time() - t0) / done_count
                print(f"    ... {done_count}/{len(todo)} done, "
                      f"~{per * (len(todo) - done_count) / 60:.1f} min left",
                      flush=True)

        if jobs <= 1:
            for job in todo:
                if stop_event and stop_event.is_set():
                    paused = True
                    break
                handle_result(bp.ocr_source_page(job))
        else:
            # Bounded window: keep at most `jobs` pages in flight so Pause
            # finishes only the active page(s) instead of queueing the whole book.
            pending = iter(todo)
            in_flight = set()
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                def fill():
                    while len(in_flight) < jobs:
                        if stop_event and stop_event.is_set():
                            return False
                        try:
                            job = next(pending)
                        except StopIteration:
                            return True
                        in_flight.add(pool.submit(bp.ocr_source_page, job))
                    return True

                while fill() or in_flight:
                    if not in_flight:
                        break
                    finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        handle_result(fut.result())
                    if stop_event and stop_event.is_set():
                        paused = True
                        if not in_flight:
                            break

    if not book["pages"]:
        print("no pages finished")
        return False

    # Always flush on exit (complete, paused, or partial failure)
    save_outputs(outdir, book)

    order = sorted(book["pages"], key=bp.pid_sort_key)
    review = [pid for pid in order if book["pages"][pid]["status"] == "review"]
    blanks = [pid for pid in order if book["pages"][pid]["status"] == "blank"]

    if paused:
        print(f"\npaused cleanly - saved {len(order)} page(s) to pages.json")
        print("re-run the same command to resume right where you left off.")
        return False

    print(f"wrote pages.json ({len(order)} page(s), {len(blanks)} blank)")
    if review:
        print(f"{len(review)} page(s) flagged for review: {', '.join(review)}")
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
    ap.add_argument("--save-every", type=int, default=10,
                    help="checkpoint pages.json every N finished pages (default: 10)")
    ap.add_argument("--no-deskew", action="store_true",
                    help="don't straighten tilted pages")
    ap.add_argument("--force-ocr", action="store_true",
                    help="OCR every page, even if it has selectable text")
    ap.add_argument("--engine", choices=["auto", "chrome", "tesseract"],
                    default="auto", help="auto = Chrome OCR if it is set up")
    ap.add_argument("--redo-pages", default=None,
                    help="re-OCR only specific source pages, e.g. 12,15-17")
    ap.add_argument("--redo", action="store_true",
                    help="delete previous OCR results of these books first")
    ap.add_argument("--blur-threshold", type=float, default=100.0,
                    help="text-region Laplacian variance below this = flag page")
    ap.add_argument("--conf-threshold", type=float, default=60.0)
    args = ap.parse_args()

    exe = bp.configure_tesseract()
    problem = None
    if not exe:
        problem = "Tesseract not found. Run: python scripts/00_setup.py"
    elif bp.missing_langs(args.lang):
        missing = bp.missing_langs(args.lang)
        problem = (f"Language file(s) missing: {', '.join(missing)}. "
                   f"Run: python scripts/00_setup.py --langs {' '.join(missing)}")
    uses_chrome = args.engine == "chrome" or (
        args.engine == "auto" and bp.chrome_available())
    if problem and not uses_chrome:
        print(problem)
        if args.force_ocr:
            return 1
        print("continuing: pages with selectable text will still work")

    jobs = args.jobs or max(1, min(4, (os.cpu_count() or 2) // 2))

    # Note: accepts filenames in raw/ for now; later a GUI picker can pass
    # full paths directly via ocr_pdf(path) or a 2-line Path fallback here.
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

    stop_event = threading.Event()

    def on_sigint(_sig, _frame):
        if stop_event.is_set():
            print("\nforce stopping...", flush=True)
            raise KeyboardInterrupt
        print("\npausing after current page(s) finish... (Ctrl+C again to force)",
              flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, on_sigint)

    print(f"tesseract: {bp.tesseract_version()} | parallel pages: {jobs}")
    ok = True
    for pdf_path in targets:
        if stop_event.is_set():
            break
        ok = ocr_pdf(
            pdf_path,
            lang=args.lang,
            dpi=args.dpi,
            double_pages=args.double_pages,
            deskew=not args.no_deskew,
            force_ocr=args.force_ocr,
            engine=args.engine,
            pages_spec=args.pages,
            jobs=jobs,
            save_every=max(1, args.save_every),
            redo=args.redo,
            redo_pages=args.redo_pages,
            blur_threshold=args.blur_threshold,
            conf_threshold=args.conf_threshold,
            stop_event=stop_event,
        ) and ok
    if ok:
        print("\nnext step: python scripts/02_paragraphs.py")
    return 0 if ok else 1


if __name__ == "__main__":
    bp.run_script(main)