#!/usr/bin/env python3
"""
02_paragraphs.py - merge OCR lines into clean paragraphs (step 2).

    python scripts/02_paragraphs.py              # all books in data/01_*
    python scripts/02_paragraphs.py sample_book  # just one

Reads  data/01_<name>/pages.json
Writes data/02_<name>/paragraphs.json, paragraphs.txt
       data/02_<name>/review.txt  - everything removed or guessed; read this!

Optional: pip install wordfreq  (better decisions about line-end hyphens)

A paragraph breaks when there is a layout break (big gap, font size change),
or when a sentence ends AND the next line is indented / the last line is short.
Pages are processed as one stream, so paragraphs can continue across pages.
Assumes single-column pages.
"""
import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bp_common as bp

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

LANGS = {"ron": "ro", "eng": "en", "dan": "da", "deu": "de", "fra": "fr",
         "spa": "es", "ita": "it", "nld": "nl", "swe": "sv", "por": "pt"}
# short word parts that normally keep their hyphen
CLITICS = {"ro": {"s", "n", "m", "l", "i", "v", "ți", "mi", "și", "într",
                  "dintr", "printr", "le", "o", "a", "au", "ai"}}
SENT_END = re.compile(r"[.!?…][\"'”’»“)\]]*$")
EDGE_NUM = re.compile(r"^(?:\d{1,4}|[ivxl]{1,6})\b|\b(?:\d{1,4}|[ivxl]{1,6})$")
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def height(line):
    return line["bottom"] - line["top"]


def header_key(text):
    return re.sub(r"[\d\W_]+", "", text.lower())


def percentile(values, q):
    v = sorted(values)
    return v[round(q * (len(v) - 1))]


def strip_furniture(pages, body_h, body_gap, log):
    """Drop page numbers and running headers/footers (small, set apart lines)."""
    edges = Counter()
    for _, lines in pages:
        for l in {0: lines[0], 1: lines[-1]}.values():
            edges[header_key(l["text"])] += 1
    for pid, lines in pages:
        for idx in (0, -1):
            if not lines:
                break
            l = lines[idx]
            text = l["text"].strip()
            bare = bool(re.fullmatch(r"\W*(\d{1,4}|[ivxl]{1,6})\W*", text))
            if len(lines) > 1:
                other = lines[1] if idx == 0 else lines[-2]
                gap = (other["top"] - l["bottom"]) if idx == 0 \
                    else (l["top"] - other["bottom"])
            else:
                gap = 0
            key = header_key(text)
            running = (gap > 1.5 * body_gap and height(l) <= 1.05 * body_h
                       and len(text) < 90
                       and (EDGE_NUM.search(text) or (key and edges[key] >= 3)))
            if bare or running:
                log.append(f"p.{pid} removed header/footer: {text}")
                lines.pop(idx)


def measure(lines):
    """Margins of one page (left and right pages often differ)."""
    return (percentile([l["left"] for l in lines], 0.2),
            percentile([l["right"] for l in lines], 0.9))


def is_break(prev, nxt, body_h, body_gap, justified, usual_top):
    a, b = prev["line"], nxt["line"]
    same_page = prev["pid"] == nxt["pid"]
    if same_page and b["top"] - a["bottom"] > 2.0 * body_gap:
        return True
    ratio = height(b) / max(height(a), 1)
    if (ratio > 1.35 or ratio < 0.7) and not b["text"][:1].islower():
        return True
    if b["text"][:1].islower():
        return False
    text = a["text"].rstrip()
    if not same_page and not SENT_END.search(text) and not text.endswith("-"):
        # title pages, dedications, chapter openings have no punctuation
        sunk = b["top"] > usual_top + 3 * body_h
        set_off = (a["left"] - prev["left"] > 4 * body_h
                   or a["right"] < prev["right"] - 1.5 * body_h)
        if sunk or set_off:
            return True
    indent = b["left"] - nxt["left"]
    indented = 0.6 * body_h < indent < 4 * body_h
    if text.endswith(":"):
        return indented or b["text"].startswith(("—", "–", "-", "„", "«"))
    if not SENT_END.search(text):
        return False
    short = justified and a["right"] < prev["right"] - 1.5 * body_h
    return indented or short


def join_hyphen(left, right, vocab, lang):
    """Return (keep_hyphen, unsure) for 'left-' at a line end + 'right'."""
    joined, hyph = (left + right).lower(), f"{left}-{right}".lower()
    if vocab[hyph] > vocab[joined]:
        return True, False
    if vocab[joined]:
        return False, False
    if {left.lower(), right.lower()} & CLITICS.get(lang, set()):
        return True, True
    if zipf_frequency and lang:
        return False, zipf_frequency(joined, lang) == 0
    return False, True


def merge(lines, vocab, lang, log):
    text = lines[0]["line"]["text"].strip()
    for item in lines[1:]:
        nxt = item["line"]["text"].strip()
        m = re.search(r"([^\W\d_]+)-$", text)
        r = re.match(r"[^\W\d_]+", nxt)
        if m and r and nxt[0].islower():
            keep, unsure = join_hyphen(m[1], r[0], vocab, lang)
            if unsure:
                word = f"{m[1]}-{r[0]}" if keep else m[1] + r[0]
                log.append(f"p.{item['pid']} check hyphen: {word}")
            text = (text if keep else text[:-1]) + nxt
        else:
            text += " " + nxt
    # OCR often reads the long dash as "="
    text, n = re.subn(r"(?<=\s)=(?=[\s,.;:])", "—", text)
    if n:
        log.append(f"p.{lines[0]['pid']} replaced {n} '=' with a dash")
    # a hyphen standing alone between words is really a long dash
    text = re.sub(r"(?<=\s)-(?=\s)", "—", text)
    return re.sub(r"\s+", " ", text)


def build(ckpt, min_conf):
    pages = [(pid, list(ckpt["pages"][pid]["lines"]))
             for pid in sorted(ckpt["pages"], key=bp.pid_sort_key)]
    pages = [p for p in pages if p[1]]
    if not pages:
        return [], []
    all_lines = [l for _, ls in pages for l in ls]
    body_h = statistics.median(height(l) for l in all_lines)
    gaps = [b["top"] - a["bottom"] for _, ls in pages for a, b in zip(ls, ls[1:])]
    body_gap = max(statistics.median(gaps) if gaps else 0, 0.3 * body_h)
    log = []
    for pid, lines in pages:        # specks read as a lone symbol
        lines[:] = [l for l in lines if not re.fullmatch(r"[^\w\s]", l["text"])]
    strip_furniture(pages, body_h, body_gap, log)

    stream = []
    for pid, lines in pages:
        if lines:
            left, right = measure(lines)
            stream += [{"pid": pid, "line": l, "left": left, "right": right}
                       for l in lines]
    if not stream:
        return [], log
    full = sum(s["line"]["right"] >= s["right"] - body_h for s in stream)
    justified = full / len(stream) > 0.6

    vocab = Counter()
    for s in stream:
        # a word cut by the line end must not count as a word
        words = re.sub(r"\S*-$", "", s["line"]["text"])
        vocab.update(w.lower() for w in WORD.findall(words))

    usual_top = statistics.median(ls[0]["top"] for _, ls in pages if ls)
    groups = [[stream[0]]]
    for prev, nxt in zip(stream, stream[1:]):
        if is_break(prev, nxt, body_h, body_gap, justified, usual_top):
            groups.append([])
        groups[-1].append(nxt)

    lang = LANGS.get(ckpt.get("lang", "").split("+")[0])
    paragraphs = []
    for n, g in enumerate(groups, 1):
        conf = round(statistics.mean(s["line"]["conf"] for s in g), 1)
        paragraphs.append({
            "n": n,
            "page": g[0]["pid"],
            "end_page": g[-1]["pid"],
            "mean_conf": conf,
            "low_conf": conf < min_conf,
            "text": merge(g, vocab, lang, log),
        })
    return paragraphs, log


def process_book(step1_dir, args):
    pages_path = step1_dir / "pages.json"
    if not pages_path.exists():
        print(f"[skip] {step1_dir.name}: no pages.json (run 01 first)")
        return
    ckpt = json.loads(pages_path.read_text(encoding="utf-8"))
    outdir = bp.DATA / step1_dir.name.replace("01_", "02_", 1)
    outdir.mkdir(parents=True, exist_ok=True)
    paragraphs, log = build(ckpt, args.min_conf)

    bp.write_json_atomic(outdir / "paragraphs.json",
                         {"book": ckpt.get("pdf", step1_dir.name),
                          "count": len(paragraphs),
                          "paragraphs": paragraphs}, indent=2)
    bp.write_text_atomic(outdir / "paragraphs.txt", "".join(
        f"[{p['n']:04d}] p.{p['page']}{' [low-conf]' if p['low_conf'] else ''} "
        f"{p['text']}\n\n" for p in paragraphs))
    bp.write_text_atomic(outdir / "review.txt", "\n".join(log) + "\n")
    print(f"{step1_dir.name}: {len(paragraphs)} paragraphs, "
          f"{len(log)} notes in review.txt")


def main():
    ap = argparse.ArgumentParser(description="step 2: lines -> paragraphs")
    ap.add_argument("books", nargs="*", help="book names (default: all)")
    ap.add_argument("--min-conf", type=float, default=60.0)
    args = ap.parse_args()
    targets = sorted(bp.DATA.glob("01_*"))
    if args.books:
        targets = [t for t in targets if t.name[3:] in args.books]
    if not targets:
        print("nothing found in data/ - run 01_ocr.py first")
        return 1
    for t in targets:
        process_book(t, args)
    return 0


if __name__ == "__main__":
    bp.run_script(main)
