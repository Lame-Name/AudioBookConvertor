#!/usr/bin/env python3
"""
02_paragraphs.py - merge OCR lines into paragraphs (step 2).

    python scripts/02_paragraphs.py              # all books in data/01_*
    python scripts/02_paragraphs.py sample_book  # just one

Reads  data/01_<name>/pages.json  (needs step 01 done first)
Writes data/02_<name>/paragraphs.json  - readable, one entry per paragraph
       data/02_<name>/paragraphs.txt   - the same, human-friendly numbered list

How a paragraph break is detected (no indentation needed - we use pixel data):
  * the line ENDS with sentence punctuation  (. ! ? : ; " ” »)  AND
  * the NEXT line starts with a capital letter (or digit)  AND
  * the line is SHORT (right edge well left of the margin)
    OR there is an unusually BIG vertical gap before the next line
Page footers / page numbers become their own paragraph and are only flagged
(maybe_pagenum) - deleting them happens in the cleanup step.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bp_common as bp

TERMINAL = tuple(".!?:;\"”»)")
PAGENUM = re.compile(r"^\s*[-–—.]?\s*[0-9ivxlcdmIVXLCDM]+\s*[-–—.]?\s*$")


def ends_sentence(text):
    return text.rstrip().endswith(TERMINAL)


def starts_capital(text):
    m = re.search(r"[0-9A-Za-zÀ-ž]", text)
    if not m:
        return False
    c = m.group(0)
    return c.isdigit() or c.isupper()


def page_parts_to_paragraphs(part, gap_mult, short_ratio):
    """One page part (its list of OCR lines) -> list of paragraph dicts."""
    lines = part["lines"]
    if not lines:
        return []
    # vertical rhythm of this page
    gaps = [lines[i + 1]["top"] - lines[i]["bottom"]
            for i in range(len(lines) - 1)]
    median_gap = statistics.median(gaps) if gaps else 0
    # text margins: use the fullest lines as the margin reference
    margin_right = max(l["right"] for l in lines)
    full = [l for l in lines if l["right"] >= margin_right - 5] or lines
    margin_left = statistics.median(l["left"] for l in full)
    text_width = max(margin_right - margin_left, 1)

    paras, current = [], [lines[0]]
    for i in range(len(lines) - 1):
        cur, nxt = lines[i], lines[i + 1]
        gap = nxt["top"] - cur["bottom"]
        short = (cur["right"] - cur["left"]) < short_ratio * text_width
        # Rule A (layout): clearly blank line -> break, regardless of punctuation
        blank_line = median_gap > 0 and gap > 2.0 * median_gap
        # Rule B (text): sentence end + capital start + (short line or wide gap)
        wide_gap = median_gap > 0 and gap > gap_mult * median_gap
        if blank_line or (ends_sentence(cur["text"])
                          and starts_capital(nxt["text"])
                          and (short or wide_gap)):
            paras.append(current)
            current = [nxt]
        else:
            current.append(nxt)
    paras.append(current)

    out = []
    for plines in paras:
        text = " ".join(l["text"] for l in plines).strip()
        if not text:
            continue
        out.append({
            "text": text,
            "mean_conf": round(statistics.mean(l["conf"] for l in plines), 1),
            "maybe_pagenum": bool(PAGENUM.match(text)),
        })
    return out


def process_book(step1_dir, args):
    pages_path = step1_dir / "pages.json"
    if not pages_path.exists():
        print(f"[skip] {step1_dir.name}: no pages.json (run 01 first)")
        return
    ckpt = json.loads(pages_path.read_text(encoding="utf-8"))
    outdir = bp.DATA / step1_dir.name.replace("01_", "02_", 1)
    outdir.mkdir(parents=True, exist_ok=True)

    paragraphs = []
    for pid in sorted(ckpt["pages"], key=bp.pid_sort_key):
        for para in page_parts_to_paragraphs(ckpt["pages"][pid],
                                             args.gap_mult,
                                             args.short_ratio):
            para["page"] = pid
            para["low_conf"] = para["mean_conf"] < args.min_conf
            paragraphs.append(para)

    for n, p in enumerate(paragraphs, 1):
        p["n"] = n

    doc = {"book": ckpt.get("pdf", step1_dir.name),
           "count": len(paragraphs),
           "paragraphs": paragraphs}
    (outdir / "paragraphs.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(outdir / "paragraphs.txt", "w", encoding="utf-8") as f:
        for p in paragraphs:
            flags = (" [low-conf]" if p["low_conf"] else "") + \
                    (" [page-num?]" if p["maybe_pagenum"] else "")
            f.write(f"[{p['n']:04d}] p.{p['page']}{flags} {p['text']}\n\n")

    low = sum(1 for p in paragraphs if p["low_conf"])
    pn = sum(1 for p in paragraphs if p["maybe_pagenum"])
    words = sum(len(p["text"].split()) for p in paragraphs)
    print(f"\n### {ckpt.get('pdf', step1_dir.name)} -> {outdir.name}/")
    print(f"{len(paragraphs)} paragraphs | {words} words "
          f"(avg {words // max(len(paragraphs), 1)}) | "
          f"{low} low-conf | {pn} page-number candidates")


def main():
    ap = argparse.ArgumentParser(description="step 2: lines -> paragraphs")
    ap.add_argument("books", nargs="*",
                    help="book names as in data/01_<name> (default: all)")
    ap.add_argument("--gap-mult", type=float, default=1.6,
                    help="gap this many times larger than normal = paragraph break")
    ap.add_argument("--short-ratio", type=float, default=0.75,
                    help="line shorter than this fraction of text width = short")
    ap.add_argument("--min-conf", type=float, default=60.0,
                    help="paragraphs below this OCR confidence are flagged")
    args = ap.parse_args()

    targets = sorted(bp.DATA.glob("01_*"))
    if args.books:
        wanted = {f"01_{b}" for b in args.books}
        targets = [t for t in targets if t.name in wanted]
    if not targets:
        print("nothing found in data/ - run 01_ocr.py first")
        return 1
    for t in targets:
        process_book(t, args)
    print("\nnext step: python scripts/03_chapters.py (when it exists)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
