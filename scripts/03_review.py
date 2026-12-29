#!/usr/bin/env python3
"""
03_review.py - check and correct the text before TTS (step 3).

    python scripts/03_review.py              # menu, for all books in data/02_*
    python scripts/03_review.py ISDR1        # just one

Add rules from the menu; each one is saved in data/03_<book>/rules.txt and
applied at once. final.txt is always rebuilt from step 2, so removing a rule
undoes it. Step 02 files are never changed.
"""
import argparse
import json
import re
import sys
import unicodedata
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bp_common as bp

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

RULES_HELP = """# Your corrections for this book. Lines starting with # are ignored.
# Replace a word or phrase everywhere (whole words, case matters):
#     Tărilor => Țărilor
#     rod al credinței => — rod al credinței
# Leave out pages or single paragraphs:
#     skip pages 1-3
#     skip paragraph 12
# Remove very short paragraphs (here: fewer than 3 characters):
#     remove shorter than 3
"""
# Cyrillic / Greek letters that OCR confuses with Latin ones
LOOKALIKE = str.maketrans("аеорсхуикмтнвАВЕКМНОРСТХοαіѕјІ",
                          "aeopcxyukmthbABEKMHOPCTXoaisjI")
ROMANIAN = set("abcdefghijklmnopqrstuvwxyzăâîșț")
NORMAL_PUNCT = set(" .,;:!?…'\"’‘“”„«»()[]-–—/%&+*§°")
DIACRITICS = {"a": "aăâ", "i": "iî", "s": "sș", "t": "tț",
              "ă": "ăâa", "â": "âa", "î": "îi", "ș": "șs", "ț": "țt"}
WORD = re.compile(r"[^\W\d_]+")


def fix_lookalikes(text, changes):
    """Fix words that MIX Latin with Cyrillic/Greek letters (cи -> cu)."""
    def fix(m):
        word = m[0]
        names = [unicodedata.name(c, "") for c in word]
        latin = any(n.startswith("LATIN") for n in names)
        other = any(n.startswith(("CYRILLIC", "GREEK")) for n in names)
        if latin and other:
            new = word.translate(LOOKALIKE)
            if new != word:
                changes.append(f"{word} -> {new}")
            return new
        return word
    return WORD.sub(fix, text)


def suggest(word):
    """A much more common spelling that differs only in diacritics."""
    low = word.lower()
    spots = [i for i, c in enumerate(low) if c in DIACRITICS]
    if not spots or len(spots) > 7:
        return None
    best, score = None, zipf_frequency(low, "ro") + 1.5
    for combo in product(*(DIACRITICS[low[i]] for i in spots)):
        chars = list(low)
        for i, c in zip(spots, combo):
            chars[i] = c
        cand = "".join(chars)
        if zipf_frequency(cand, "ro") > max(score, 2.5):
            best, score = cand, zipf_frequency(cand, "ro")
    if best and word[0].isupper():
        best = best[0].upper() + best[1:]
    return best


def read_rules(path):
    replace, pages, paras, bad, shortest = [], set(), set(), [], 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"skip (pages?|paragraphs?) (\d+)(?:-(\d+))?", line)
        short = re.fullmatch(r"remove shorter than (\d+)", line)
        if short:
            shortest = max(shortest, int(short[1]))
        elif m:
            target = pages if m[1].startswith("page") else paras
            target.update(range(int(m[2]), int(m[3] or m[2]) + 1))
        elif "=>" in line:
            old, new = (p.strip() for p in line.split("=>", 1))
            if old:
                replace.append((old, new))
        else:
            bad.append(line)
    return replace, pages, paras, bad, shortest


def process_book(step2_dir):
    source = step2_dir / "paragraphs.json"
    if not source.exists():
        print(f"[skip] {step2_dir.name}: run step 02 first")
        return
    data = json.loads(source.read_text(encoding="utf-8"))
    outdir = bp.DATA / step2_dir.name.replace("02_", "03_", 1)
    outdir.mkdir(parents=True, exist_ok=True)
    rules_path = outdir / "rules.txt"
    if not rules_path.exists():
        bp.write_text_atomic(rules_path, RULES_HELP)
    replace, skip_pages, skip_paras, bad, shortest = read_rules(rules_path)

    used = [0] * len(replace)
    final, auto, odd, spelling = [], [], {}, {}
    for p in data["paragraphs"]:
        page = int(re.match(r"\d+", str(p["page"]))[0])
        if page in skip_pages or p["n"] in skip_paras:
            continue
        text = unicodedata.normalize("NFC", p["text"])
        text = text.translate(str.maketrans("şţŞŢ", "șțȘȚ"))
        changes = []
        text = fix_lookalikes(text, changes)
        auto += [f"p.{p['page']} [{p['n']}] {c}" for c in changes]
        for i, (old, new) in enumerate(replace):
            left = r"(?<!\w)" if old[0].isalnum() else ""
            right = r"(?!\w)" if old[-1].isalnum() else ""
            text, count = re.subn(left + re.escape(old) + right,
                                  lambda m: new, text)
            used[i] += count
        if len(text.strip()) < shortest:
            continue
        final.append({**p, "text": text})

        where = f"p.{p['page']} [{p['n']}]"
        for m in re.finditer(r"\S+", text):
            strange = [c for c in m[0] if not c.isdigit()
                       and c.lower() not in ROMANIAN and c not in NORMAL_PUNCT]
            if strange:
                context = text[max(m.start() - 30, 0):m.end() + 30]
                odd[f"{where} {''.join(strange)}  ...{context}..."] = None
        if zipf_frequency:
            for word in WORD.findall(text):
                if len(word) > 2 and word not in spelling:
                    spelling[word] = (suggest(word),
                                      zipf_frequency(word.lower(), "ro"), where)

    report = []
    def section(title, lines):
        if lines:
            report.extend([f"== {title} ==", *lines, ""])
    section("lines in rules.txt I did not understand", bad)
    section("rules that matched nothing",
            [f"{o} => {n}" for (o, n), c in zip(replace, used) if not c])
    section("fixed automatically (check them)", auto)
    section("unusual characters", list(odd))
    section("probably missing diacritics - copy the right ones into rules.txt",
            [f"{w} => {s}    ({at})" for w, (s, _, at) in spelling.items() if s])
    section("unknown words (typo, name or rare word)",
            [f"{w}    ({at})" for w, (s, z, at) in spelling.items()
             if not s and z == 0])
    if not zipf_frequency:
        report.append("pip install wordfreq  to also get spelling checks")

    bp.write_json_atomic(outdir / "final.json",
                         {"book": data["book"], "paragraphs": final}, indent=2)
    bp.write_text_atomic(outdir / "final.txt",
                         "".join(p["text"] + "\n\n" for p in final))
    bp.write_text_atomic(outdir / "check.txt", "\n".join(report) + "\n")
    print(f"{step2_dir.name}: {len(final)} paragraphs, {sum(used)} rule "
          f"replacements -> {outdir}")
    return outdir


def ask(question):
    return input(question).strip()


def load_paragraphs(step2_dir):
    text = (step2_dir / "paragraphs.json").read_text(encoding="utf-8")
    return json.loads(text)["paragraphs"]


def new_rule(choice, paragraphs):
    """Ask the questions for one menu choice; return a rule line or None."""
    if choice == "1":
        old = ask("Find (exact word or phrase): ")
        if not old or "=>" in old or old.startswith("#"):
            return None
        new = ask("Replace with: ")
        hits = [p for p in paragraphs
                if re.search((r"(?<!\w)" if old[0].isalnum() else "") + re.escape(old)
                             + (r"(?!\w)" if old[-1].isalnum() else ""), p["text"])]
        rule = f"{old} => {new}"
    elif choice == "2":
        n = ask("Remove paragraphs with fewer than how many characters? ")
        if not n.isdecimal():
            return None
        hits = [p for p in paragraphs if len(p["text"].strip()) < int(n)]
        rule = f"remove shorter than {n}"
    else:
        kind = "pages" if choice == "3" else "paragraph"
        n = ask(f"Which {kind}? (like 5 or 1-3): ").replace(" ", "")
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", n)
        if not m:
            return None
        wanted = range(int(m[1]), int(m[2] or m[1]) + 1)
        hits = [p for p in paragraphs if
                (int(re.match(r"\d+", str(p["page"]))[0]) if choice == "3"
                 else p["n"]) in wanted]
        rule = f"skip {kind} {n}"
    print(f"\nThis affects {len(hits)} paragraph(s):")
    for p in hits[:5]:
        print(f"  [{p['n']}] p.{p['page']}: {p['text'][:70]}")
    if not hits or ask("Save this rule? (y/n): ").lower() != "y":
        return None
    return rule


def menu(step2_dir):
    outdir = process_book(step2_dir)
    if not outdir or not sys.stdin.isatty():
        return
    rules_path = outdir / "rules.txt"
    while True:
        print("\n1 replace text   2 remove short paragraphs   3 skip pages"
              "\n4 skip a paragraph   5 show things to check   6 show/delete rules"
              "\n7 reload (after editing files by hand)   Enter = finished")
        choice = ask("Choice: ")
        if not choice:
            return
        lines = rules_path.read_text(encoding="utf-8-sig").splitlines()
        rules = [l for l in lines if l.strip() and not l.strip().startswith("#")]
        if choice in ("1", "2", "3", "4"):
            rule = new_rule(choice, load_paragraphs(step2_dir))
            if not rule:
                print("nothing changed")
                continue
            lines.append(rule)
        elif choice == "5":
            print((outdir / "check.txt").read_text(encoding="utf-8"))
            continue
        elif choice == "6":
            for i, rule in enumerate(rules, 1):
                print(f"  {i}. {rule}")
            n = ask("Number to delete (Enter = none): " if rules else "No rules yet. ")
            if not (n.isdecimal() and 0 < int(n) <= len(rules)):
                continue
            lines.remove(rules[int(n) - 1])
        elif choice != "7":
            continue
        bp.write_text_atomic(rules_path, "\n".join(lines) + "\n")
        process_book(step2_dir)


def main():
    ap = argparse.ArgumentParser(description="step 3: check and correct")
    ap.add_argument("books", nargs="*", help="book names (default: all)")
    args = ap.parse_args()
    targets = sorted(bp.DATA.glob("02_*"))
    if args.books:
        targets = [t for t in targets if t.name[3:] in args.books]
    if not targets:
        print("nothing found in data/ - run 02_paragraphs.py first")
        return 1
    for t in targets:
        print(f"\n##### {t.name[3:]} #####")
        menu(t)
    return 0


if __name__ == "__main__":
    bp.run_script(main)
