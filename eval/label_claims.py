"""Interactive labelling for eval/claims.csv.

Run from the repository root:

    python eval/label_claims.py
    python eval/label_claims.py --relabel EV-11      # revisit specific rows
    python eval/label_claims.py --review             # walk what is already labelled

Shows one claim at a time with the corpus papers behind it, takes your verdict,
and writes it straight back to `claims.csv`. The reading is the work; this only
removes the CSV editing around it.

Three things it deliberately does not do.

It **never shows the system's answer** — not the verdict, not relevance scores,
not coverage signals. `candidate_worksheet.md` omits them for the same reason: a
label formed after seeing what the pipeline said is no longer independent of the
thing it is meant to be scoring, and an evaluation built from those labels
measures agreement rather than accuracy.

It **never suggests a verdict.** There is no default, no "press enter to
accept". Every label is typed.

It **saves after every single answer**, so quitting, crashing or closing the
terminal costs at most the row you were on. Labelling 50 claims is a couple of
sessions' work and nobody should have to finish it in one sitting.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLAIMS_PATH = REPO_ROOT / "eval" / "claims.csv"
WORKSHEET_PATH = REPO_ROOT / "eval" / "candidate_worksheet.md"

VERDICTS = {
    "s": "SUPPORTED",
    "c": "CONTRADICTED",
    "x": "CONFLICTING",
    "i": "INSUFFICIENT_EVIDENCE",
}
GRADES = {"h": "HIGH", "m": "MODERATE", "l": "LOW", "v": "VERY_LOW"}

FIELDNAMES = [
    "claim_id",
    "claim_text",
    "domain_topic",
    "expected_verdict",
    "expected_grade",
    "contested",
    "off_corpus",
    "notes",
    "labeller",
    "labelled_date",
]


# --- terminal -------------------------------------------------------------
#
# Windows consoles still default to cp1252, which cannot encode box-drawing
# characters — printing one raises UnicodeEncodeError and takes the session
# down mid-claim. Ask for UTF-8, then check whether it was actually granted
# rather than assuming, and fall back to ASCII if not.

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass


def _supported(sample: str) -> bool:
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        sample.encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


_UNICODE_OK = _supported("─═·✓")
GLYPHS = {
    "thin": "─" if _UNICODE_OK else "-",
    "thick": "═" if _UNICODE_OK else "=",
    "bullet": "·" if _UNICODE_OK else "*",
    "tick": "✓" if _UNICODE_OK else "+",
}


def width() -> int:
    return min(shutil.get_terminal_size((100, 30)).columns, 100)


def rule(weight: str = "thin") -> str:
    return GLYPHS.get(weight, weight) * width()


def wrap(text: str, indent: str = "", hang: str | None = None) -> str:
    """Wrap to the terminal width.

    `hang` is the indent for continuation lines; it defaults to `indent`. A
    bullet belongs on the first line only — repeating it down the wrap turns one
    item into several.
    """
    import textwrap

    hang = " " * len(indent) if hang is None and indent.strip() else (hang or indent)
    return "\n".join(
        textwrap.fill(
            line, width=width() - len(indent), initial_indent=indent, subsequent_indent=hang
        )
        if line.strip()
        else ""
        for line in text.splitlines()
    )


# --- worksheet ------------------------------------------------------------


def load_worksheet() -> dict[str, str]:
    """Map claim_id -> the markdown block describing it, papers included.

    Parsed rather than regenerated because regenerating would mean loading the
    embedding model and the FAISS index, and this tool has no need to retrieve
    anything — `propose_candidates.py` already did that.
    """
    if not WORKSHEET_PATH.exists():
        sys.exit(
            f"No worksheet at {WORKSHEET_PATH}.\n"
            "Generate it first:  python eval/propose_candidates.py"
        )

    text = WORKSHEET_PATH.read_text(encoding="utf-8")
    blocks: dict[str, str] = {}
    heading = re.compile(r"^### `(EV-\d+)`", re.M)

    matches = list(heading.finditer(text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end]
        # Drop the claim text that trails the heading; the CSV is authoritative
        # for that and showing two copies invites them to drift apart.
        body = body.split("\n", 1)[1] if "\n" in body else body
        blocks[match.group(1)] = body.strip()
    return blocks


def render_block(block: str) -> str:
    """Strip markdown emphasis so the block reads cleanly in a terminal."""
    out = []
    for line in block.splitlines():
        line = line.replace("**", "").replace("  \n", "\n").rstrip()
        if line.startswith("> "):
            out.append(wrap(line[2:], indent="    "))
        elif line.startswith("- "):
            out.append(wrap(line[2:], indent="  " + GLYPHS["bullet"] + " "))
        elif line.startswith("<") and line.endswith(">"):
            out.append(f"    {line[1:-1]}")
        else:
            out.append(wrap(line))
    return "\n".join(out)


# --- csv ------------------------------------------------------------------


def load_rows() -> list[dict[str, str]]:
    if not CLAIMS_PATH.exists():
        sys.exit(
            f"No claim set at {CLAIMS_PATH}.\n"
            "Generate it first:  python eval/propose_candidates.py --write-claims"
        )
    with open(CLAIMS_PATH, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_rows(rows: list[dict[str, str]]) -> None:
    """Rewrite the whole file. Called after every answer, so a crash costs one row."""
    tmp = CLAIMS_PATH.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDNAMES})
    tmp.replace(CLAIMS_PATH)


# --- prompting ------------------------------------------------------------


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print("\n\nStopped. Everything answered so far is saved.")
        sys.exit(0)


def ask_verdict() -> str | None:
    """Returns a verdict, or None to skip this claim."""
    print("\n  [s] SUPPORTED    [c] CONTRADICTED    [x] CONFLICTING    [i] INSUFFICIENT")
    print("  [?] what these mean    [k] skip for now    [q] save and quit")
    while True:
        answer = ask("\n  verdict > ").lower()
        if answer in VERDICTS:
            return VERDICTS[answer]
        if answer == "k":
            return None
        if answer == "q":
            print("\nSaved. Re-run to pick up where you left off.")
            sys.exit(0)
        if answer == "?":
            print(wrap(VERDICT_HELP, indent="  "))
            continue
        print("  Not one of the options.")


def ask_grade() -> str:
    print("\n  Certainty in that verdict — optional, scored only where present.")
    print("  [h] HIGH   [m] MODERATE   [l] LOW   [v] VERY_LOW   [enter] leave blank")
    while True:
        answer = ask("\n  grade > ").lower()
        if answer == "":
            return ""
        if answer in GRADES:
            return GRADES[answer]
        print("  Not one of the options.")


VERDICT_HELP = """
SUPPORTED — the retrieved literature points at the claim being true.
CONTRADICTED — it points at the claim being false.
CONFLICTING — the field genuinely disagrees. This is the right answer for a
  contested topic, and it is not a hedge: a real split is a finding.
INSUFFICIENT_EVIDENCE — no verdict is warranted. Two different cases, and the
  off_corpus flag on the row decides which one the system is scored against:
  off_corpus=true means the corpus should not cover this at all, off_corpus=false
  means it does cover the topic but nothing retrieved settles it.

Label what the papers in front of you actually say, not what the claim was
drafted to demonstrate. A candidate proposed as well-supported that turns out
inconclusive is a finding about the corpus, and the label should say so.
"""


# --- main -----------------------------------------------------------------


def summarise(rows: list[dict[str, str]]) -> None:
    labelled = [r for r in rows if r["expected_verdict"].strip()]
    print(f"\n{rule('═')}")
    print(f"  {len(labelled)} of {len(rows)} labelled")
    if labelled:
        counts: dict[str, int] = {}
        for row in labelled:
            counts[row["expected_verdict"]] = counts.get(row["expected_verdict"], 0) + 1
        for verdict, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"    {verdict:<24} {count}")
    print(rule("thick"))
    if labelled:
        print("\n  Measure what you have so far:")
        print("    python eval/run_evaluation.py\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relabel", nargs="*", metavar="CLAIM_ID", help="revisit these rows")
    parser.add_argument("--review", action="store_true", help="walk rows already labelled")
    parser.add_argument("--labeller", default="", help="name recorded on each row")
    args = parser.parse_args()

    rows = load_rows()
    blocks = load_worksheet()

    if args.relabel is not None:
        wanted = {c.upper() for c in args.relabel}
        targets = [r for r in rows if r["claim_id"].upper() in wanted] if wanted else []
        if not targets:
            sys.exit(f"No rows matched {sorted(wanted)}.")
    elif args.review:
        targets = [r for r in rows if r["expected_verdict"].strip()]
        if not targets:
            sys.exit("Nothing labelled yet.")
    else:
        targets = [r for r in rows if not r["expected_verdict"].strip()]
        if not targets:
            print("\nAll 50 rows are labelled.")
            summarise(rows)
            return

    labeller = args.labeller or ask("Your name (recorded on each row) > ") or "unknown"

    print(f"\n{len(targets)} claim(s) to work through. Answers save as you go.\n")

    for position, row in enumerate(targets, start=1):
        claim_id = row["claim_id"]
        print(f"\n{rule('═')}")
        print(f"  {claim_id}   ({position} of {len(targets)})")
        print(rule("thick"))
        print(wrap(row["claim_text"], indent="  "))
        print()
        flags = []
        if row["contested"].lower() == "true":
            flags.append("contested topic — a genuine split is the expected answer")
        if row["off_corpus"].lower() == "true":
            flags.append("drafted as OFF-CORPUS — worth checking; it decides the scored reason")
        for flag in flags:
            print(wrap(f"! {flag}", indent="  "))
        if flags:
            print()
        print(rule())
        print(render_block(blocks.get(claim_id, "  (no worksheet entry found)")))
        print(rule())

        if args.review:
            print(f"\n  currently: {row['expected_verdict']}  {row['expected_grade']}")
            if ask("  change it? [y/N] > ").lower() != "y":
                continue

        verdict = ask_verdict()
        if verdict is None:
            continue
        grade = ask_grade()
        notes = ask("\n  notes — shown next to any high-confidence error [enter to skip] > ")

        row["expected_verdict"] = verdict
        row["expected_grade"] = grade
        if notes:
            row["notes"] = notes
        row["labeller"] = labeller
        row["labelled_date"] = date.today().isoformat()

        save_rows(rows)
        done = sum(1 for r in rows if r["expected_verdict"].strip())
        print(f"\n  ✓ {claim_id} = {verdict}   ({done}/{len(rows)} labelled, saved)")

    summarise(rows)


if __name__ == "__main__":
    main()
