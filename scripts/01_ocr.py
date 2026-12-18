#!/usr/bin/env python3
"""
01_ocr.py - OCR every PDF found in raw/ (step 1).

    python scripts/01_ocr.py                 # all PDFs in raw/
    python scripts/01_ocr.py one.pdf         # just raw/one.pdf
    python scripts/01_ocr.py --lang ron+eng  # bilingual books
    python scripts/01_ocr.py --double-pages  # 2 book pages per sheet
    python scripts/01_ocr.py --pages 1-5     # only some pages (testing)

For raw/mybook.pdf it writes data/01_mybook/:
    pages.json     - checkpoint (every line + coordinates + scores). Resume-safe.
    book.txt       - full plain text
    searchable.pdf - the scans with a selectable/searchable text layer

Blurry / low-confidence pages are flagged and listed at the end so you can
re-scan or hand-transcribe just those.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pymupdf
import bp_common as bp


def iter_part_images(src, ckpt, double):
    """Yield (part_id, image) in reading order, rendering each source page once."""
    cache = {}
    for pid in sorted(ckpt["pages"], key=bp.pid_sort_key):
        sp = ckpt["pages"][pid]["source_page"]
        if sp not in cache:
            cache[sp] = bp.render_page(src[sp - 1], ckpt["dpi"])
        img = cache[sp]
        if double:
            w = img.shape[1]
            img = img[:, : w // 2] if pid.endswith("a") else img[:, w // 2:]
        yield pid, img


def ocr_one_pdf(pdf_path, args):
    outdir = bp.DATA / f"01_{pdf_path.stem}"
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = outdir / "pages.json"
    ckpt = {"pdf": pdf_path.name, "dpi": args.dpi, "lang": args.lang,
            "double_pages": args.double_pages, "pages": {}}
    if ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))

    src = pymupdf.open(pdf_path)
    total = src.page_count
    print(f"\n### {pdf_path.name} ({total} pages) -> {outdir.name}/")
    flagged = []
    for pno in bp.parse_pages(args.pages, total):
        pid = f"{pno}a" if args.double_pages else str(pno)
        if pid in ckpt["pages"]:
            print(f"[skip] page {pid} already done")
            continue
        img = bp.render_page(src[pno - 1], args.dpi)
        score = bp.blur_score(img)
        if args.double_pages:
            w = img.shape[1]
            sub_imgs = [img[:, : w // 2], img[:, w // 2:]]
            pids = [f"{pno}a", f"{pno}b"]
        else:
            sub_imgs, pids = [img], [pid]

        for sub, sub_pid in zip(sub_imgs, pids):
            lines, conf = bp.ocr_image(sub, args.lang)
            need_review = (score < args.blur_threshold
                           or conf < args.conf_threshold)
            ckpt["pages"][sub_pid] = {
                "source_page": pno, "blur": round(score, 1),
                "conf": round(conf, 1), "need_review": need_review,
                "lines": lines,
            }
            tag = "  <-- CHECK (blurry/low conf)" if need_review else ""
            print(f"[{sub_pid}/{total}] blur={score:8.0f} conf={conf:5.1f} "
                  f"lines={len(lines)}{tag}", flush=True)
            if need_review:
                flagged.append(sub_pid)
        ckpt_path.write_text(json.dumps(ckpt, ensure_ascii=False, indent=1),
                             encoding="utf-8")

    order = sorted(ckpt["pages"], key=bp.pid_sort_key)
    with open(outdir / "book.txt", "w", encoding="utf-8") as f:
        for pid in order:
            f.write(f"\n\n===== [{pid}] =====\n")
            for line in ckpt["pages"][pid]["lines"]:
                f.write(line["text"] + "\n")

    images = dict(iter_part_images(src, ckpt, args.double_pages))
    bp.build_searchable_pdf([(images[pid], ckpt["pages"][pid]["lines"])
                             for pid in order],
                            outdir / "searchable.pdf", ckpt["dpi"])
    src.close()

    print("wrote pages.json, book.txt, searchable.pdf")
    if flagged:
        print(f"{len(flagged)} page(s) flagged for review: {', '.join(flagged)}")
    return outdir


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
    ap.add_argument("--blur-threshold", type=float, default=100.0,
                    help="Laplacian variance below this = flag page (tune per book)")
    ap.add_argument("--conf-threshold", type=float, default=60.0)
    args = ap.parse_args()

    exe = bp.configure_tesseract()
    if not exe:
        print("Tesseract not found. Run: python scripts/00_setup.py")
        return 1
    if not shutil.which("tesseract"):
        print(f"note: found tesseract at {exe} via disk search (not on PATH - fine)")
    first_lang = args.lang.split("+")[0]
    if not bp.have_lang(first_lang):
        print(f"Language '{first_lang}' not found for tesseract.\n"
              f"Run: python scripts/00_setup.py")
        return 1

    if args.pdfs:
        targets = [bp.RAW / name for name in args.pdfs]
        targets = [t for t in targets if t.exists()]
        if not targets:
            print("none of those files exist in raw/")
            return 1
    else:
        targets = sorted(bp.RAW.glob("*.pdf"))
        if not targets:
            print(f"no PDFs in {bp.RAW} - put a scanned book there first")
            return 1

    for pdf_path in targets:
        ocr_one_pdf(pdf_path, args)
    print("\nnext step: python scripts/02_paragraphs.py (when it exists)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
