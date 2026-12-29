#!/usr/bin/env python3
"""
04_tts.py - turn the checked text into MP3 files with Microsoft Edge voices (step 4).

    pip install -U edge-tts
    python scripts/04_tts.py --test              # short sample, listen first
    python scripts/04_tts.py                     # whole book
    python scripts/04_tts.py --voice ro-RO-EmilNeural --rate=-10%

NOTE: needs internet; the text is sent to Microsoft's online service.

The script shows a menu to set chapters by paragraph number (the [0020]
numbers in paragraphs.txt) and to fix how words are pronounced.
Safe to stop and restart: finished paragraphs are cached and not redone.
"""
import argparse
import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bp_common as bp

PART_CHARS = 30000          # size of a part when there are no chapters


def ask(question):
    return input(question).strip()


def read_chapters(path):
    """chapters.txt lines 'start-end | title' -> sorted (start, end, title)."""
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*\|\s*(.+?)\s*", line)
            if m:
                out.append((int(m[1]), int(m[2]), m[3]))
    return sorted(out)


def save_chapters(path, chapters):
    bp.write_text_atomic(path, "".join(f"{a}-{b} | {t}\n" for a, b, t in sorted(chapters)))


def split_book(paragraphs, chapters):
    """-> list of (title, paragraphs). With no chapters, cut into parts."""
    if chapters:
        return [(t, [p for p in paragraphs if a <= p["n"] <= b])
                for a, b, t in chapters]
    parts, size = [[]], 0
    for p in paragraphs:
        if size > PART_CHARS:
            parts.append([])
            size = 0
        parts[-1].append(p)
        size += len(p["text"])
    return [(f"Partea {i}", ps) for i, ps in enumerate(parts, 1)]


def show(paragraphs, what):
    """List paragraphs from a number onwards, or those containing a text."""
    if what.isdecimal():
        hits = [p for p in paragraphs if p["n"] >= int(what)]
    else:
        hits = [p for p in paragraphs if what.lower() in p["text"].lower()]
    for p in hits[:15]:
        print(f"  [{p['n']}] p.{p['page']}: {p['text'][:65]}")


def add_chapters(path, paragraphs):
    last = paragraphs[-1]["n"]
    while True:
        chapters = read_chapters(path)
        following = max((b for _, b, _ in chapters), default=0) + 1
        print(f"\nChapter {len(chapters) + 1}   (Enter on 'end' = done)")
        hint = f" [{following}]" if following <= last else ""
        start = ask(f"  start paragraph{hint}: ") or str(following)
        end = ask("  end paragraph: ")
        if not end:
            return
        if not (start.isdecimal() and end.isdecimal() and int(start) <= int(end)):
            print("  numbers only, and start must not be after end")
            continue
        a, b = int(start), int(end)
        if any(a <= y and x <= b for x, y, _ in chapters):
            print("  overlaps a chapter you already have")
            continue
        inside = [p for p in paragraphs if a <= p["n"] <= b]
        if not inside:
            print("  no paragraphs in that range")
            continue
        print(f"  starts: {inside[0]['text'][:60]}")
        print(f"  ends:   ...{inside[-1]['text'][-60:]}")
        default = inside[0]["text"][:40]
        title = ask(f"  title [{default}]: ") or default
        save_chapters(path, chapters + [(a, b, title)])


def read_pronunciations(path):
    pairs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            old, sep, new = line.partition("=>")
            if sep and old.strip():
                pairs.append((old.strip(), new.strip()))
    return pairs


def pronounce(text, pairs):
    for old, new in pairs:
        text = re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda m: new, text)
    return text


def menu(paragraphs, outdir):
    """Return True when the user wants to record."""
    path = outdir / "chapters.txt"
    while True:
        chapters = read_chapters(path)
        used = sum(any(a <= p["n"] <= b for a, b, _ in chapters) for p in paragraphs)
        print(f"\n{len(chapters)} chapter(s), {used} of {len(paragraphs)} paragraphs "
              "in chapters (the rest is NOT recorded)"
              if chapters else "\nNo chapters: the book will be cut into parts.")
        print("1 add chapters   2 find paragraphs   3 list/delete chapters"
              "\n4 fix a pronunciation   5 RECORD   Enter = quit")
        choice = ask("Choice: ")
        if not choice:
            return False
        if choice == "1":
            add_chapters(path, paragraphs)
        elif choice == "2":
            what = ask("Paragraph number or some text: ")
            if what:
                show(paragraphs, what)
        elif choice == "3":
            for i, (a, b, t) in enumerate(chapters, 1):
                print(f"  {i}. {a}-{b}  {t}")
            n = ask("Number to delete (Enter = none): ")
            if n.isdecimal() and 0 < int(n) <= len(chapters):
                del chapters[int(n) - 1]
                save_chapters(path, chapters)
        elif choice == "4":
            old = ask("Word as written: ")
            new = ask("Write it the way it should sound: ")
            if old and new:
                with open(outdir / "pronunciations.txt", "a", encoding="utf-8") as f:
                    f.write(f"{old} => {new}\n")
        elif choice == "5":
            return True


async def speak(text, path, voice, rate, limit):
    import edge_tts
    async with limit:
        tmp = path.with_suffix(".tmp")
        for attempt in range(1, 5):
            try:
                await edge_tts.Communicate(text, voice, rate=rate).save(str(tmp))
                if tmp.stat().st_size == 0:
                    raise RuntimeError("empty audio")
                tmp.replace(path)
                return
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"gave up on '{text[:50]}': {e}")
                await asyncio.sleep(5 * attempt)


async def make_audio(chapters, outdir, voice, rate, pairs=()):
    cache = outdir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    limit = asyncio.Semaphore(3)        # be gentle with the free service
    for n, (title, paragraphs) in enumerate(chapters, 1):
        files, jobs = [], {}
        for p in paragraphs:
            if not any(c.isalnum() for c in p["text"]):
                continue
            text = pronounce(p["text"], pairs)
            key = hashlib.sha1(f"{voice}|{rate}|{text}".encode()).hexdigest()
            path = cache / f"{key}.mp3"
            files.append(path)
            if not path.exists():
                jobs[path] = text
        if not files:
            continue
        print(f"[{n}/{len(chapters)}] {title} ({len(jobs)} of {len(files)} "
              "paragraphs to record)", flush=True)
        results = await asyncio.gather(
            *(speak(t, f, voice, rate, limit) for f, t in jobs.items()),
            return_exceptions=True)
        failed = [r for r in results if isinstance(r, Exception)]
        if failed:
            print(f"  {len(failed)} failed, e.g. {failed[0]}\n  run again to retry")
            return 1
        name = re.sub(r'[<>:"/\\|?*]+', "", title)[:60].strip(" .")
        with open(outdir / f"{n:02d} - {name}.mp3", "wb") as out:
            for f in files:
                out.write(f.read_bytes())
    return 0


def main():
    ap = argparse.ArgumentParser(description="step 4: text -> MP3")
    ap.add_argument("books", nargs="*", help="book names (default: all)")
    ap.add_argument("--voice", default="ro-RO-AlinaNeural")
    ap.add_argument("--rate", default="+0%", help="speed, e.g. --rate=-10%%")
    ap.add_argument("--test", action="store_true", help="only a short sample")
    args = ap.parse_args()
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("run:  pip install -U edge-tts")
        return 1
    targets = sorted(bp.DATA.glob("03_*"))
    if args.books:
        targets = [t for t in targets if t.name[3:] in args.books]
    if not targets:
        print("nothing found in data/ - run 03_review.py first")
        return 1

    status = 0
    for step3 in targets:
        data = json.loads((step3 / "final.json").read_text(encoding="utf-8"))
        paragraphs = data["paragraphs"]
        outdir = bp.DATA / step3.name.replace("03_", "04_", 1)
        outdir.mkdir(parents=True, exist_ok=True)
        if args.test:
            sample = [p for p in paragraphs if len(p["text"]) > 150][:3]
            status |= asyncio.run(make_audio(
                [("sample " + args.voice, sample)], outdir / "test",
                args.voice, args.rate,
                read_pronunciations(outdir / "pronunciations.txt")))
            print(f"listen to the file in {outdir / 'test'}")
            continue
        print(f"\n##### {step3.name[3:]} #####")
        if sys.stdin.isatty() and not menu(paragraphs, outdir):
            continue
        for old in outdir.glob("[0-9]*.mp3"):    # rebuilt from the cache
            old.unlink()
        status |= asyncio.run(make_audio(
            split_book(paragraphs, read_chapters(outdir / "chapters.txt")),
            outdir, args.voice, args.rate,
            read_pronunciations(outdir / "pronunciations.txt")))
        print(f"audio in {outdir}")
    return status


if __name__ == "__main__":
    bp.run_script(main)
