#!/usr/bin/env python
"""Synthetic contradiction fallback (pre-registration 3.3).

Used only if the real contradictions fall short of the minimum in 3.5. Nothing
is generated until both test batches are labeled and the shortfall is known.

    python scripts/make_synthetic_contradictions.py plan
        Counts the chunks the rules below could rewrite. Writes nothing and prints no text.

    python scripts/make_synthetic_contradictions.py generate --shortfall N --seed 20261023 \
        --out-dir <blind folder> --test-batches-labeled
        Writes the rewrites as a blind batch and the key. Runs once.

Rules (3.3): a rewrite changes only the claim, inside the sentence, and keeps
every other character of the provision. The heading path is never edited. A
rewrite never adds, removes or alters a condition. Both rules are mechanical; no one chooses or words a rewrite.

  Source     a current in-domain sentence chunk (data/corpus/chunks.jsonl), one per distinct text.
  Eligible   the chunk text (heading path and sentence) holds exactly one claim site in total
             under the two rules below, and that site is in the sentence. Chunks with none, with
             more than one, or with the site in the heading path are left out, so a rewrite is
             one edit and the heading stays identical.
  Number     a duration written in digits: "<n> day(s) / week(s) / month(s) / year(s)" or
             "<n>-day" and so on, with n >= 2. The rewrite doubles n ("90 days" -> "180 days").
             n = 1 is left out because doubling it would also change the unit's plural.
  Status     one phrase from STATUS_PAIRS (returnable / eligible / covered, and their
             negations) is replaced by its opposite.
  Dropped    a rewrite whose text equals an existing current or archived chunk.
  Order      eligible chunks sorted by chunk id, then random.Random("synthetic_contradictions:<seed>").shuffle.
  How many   the first min(2 x shortfall, pool) chunks in that order are rewritten and sent to
             the reference labeler, blind, as ordinary pairs (original vs rewrite; which one is
             sentence A is random per pair; neutral pair ids). A rewrite counts only if the
             reference labeler labels the pair Contradiction; the first `shortfall` confirmed
             pairs in the seeded order are used.
  Metadata   every synthetic pair is flagged synthetic and its rewrite carries the effective
             date EFFECTIVE_DATE, earlier than every current page, in the same metadata field
             as an archived snapshot's date. The scope extractor never sees that field.
  Reporting  real and synthetic contradictions are reported separately and together.

Writes (generate only)
    <out-dir>/batch_synth.csv              pair_id, sentence_a, sentence_b only, shuffled
    eval/keys/synthetic_contradictions.csv     item_id, position, source_chunk, doc, rule, original_span,
                                               new_span, rewrite_side, effective_date, synthetic,
                                               text_original, text_rewrite. Never shown to the labeler.
    eval/keys/synthetic_contradictions_meta.json
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "data", "corpus")
KEYS = os.path.join(ROOT, "eval", "keys")
EFFECTIVE_DATE = "2025-01-01"
FIRST_ID = 80001   # pair ids continue the cand-NNNNN form, above the 69,334 enumerated candidates

NUMBER = re.compile(r"\b(\d+)([- ])(days?|weeks?|months?|years?)\b", re.IGNORECASE)
STATUS_PAIRS = [
    ("cannot be returned", "can be returned"),
    ("can't be returned", "can be returned"),
    ("can be returned", "cannot be returned"),
    ("may not be returned", "may be returned"),
    ("may be returned", "may not be returned"),
    ("are not returnable", "are returnable"),
    ("is not returnable", "is returnable"),
    ("are returnable", "are not returnable"),
    ("is returnable", "is not returnable"),
    ("are not eligible", "are eligible"),
    ("is not eligible", "is eligible"),
    ("are eligible", "are not eligible"),
    ("is eligible", "is not eligible"),
    ("are not covered", "are covered"),
    ("is not covered", "is covered"),
    ("are covered", "are not covered"),
    ("is covered", "is not covered"),
]
STATUS = re.compile(r"\b(" + "|".join(re.escape(a) for a, _ in STATUS_PAIRS) + r")\b", re.IGNORECASE)
OPPOSITE = {a: b for a, b in STATUS_PAIRS}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(text):
    return " ".join(text.split())


def claim_sites(text):
    """Every place a rule could edit: (rule, start, end, replacement)."""
    sites = []
    for m in NUMBER.finditer(text):
        n = int(m.group(1))
        if n >= 2:
            sites.append(("number", m.start(1), m.end(1), str(2 * n)))
        else:
            sites.append(("number_not_rewritable", m.start(1), m.end(1), None))
    for m in STATUS.finditer(text):
        new = OPPOSITE[m.group(1).lower()]
        if m.group(1)[0].isupper():
            new = new[0].upper() + new[1:]
        sites.append(("status", m.start(1), m.end(1), new))
    return sites


def eligible_rewrites():
    """One candidate rewrite per eligible chunk, sorted by chunk id, plus the reasons chunks were left out."""
    current = read_jsonl(os.path.join(CORPUS, "chunks.jsonl"))
    archived = read_jsonl(os.path.join(CORPUS, "archive_chunks.jsonl"))
    existing = {norm(c["chunk_text"]) for c in current} | {norm(c["chunk_text"]) for c in archived}
    out, seen, why = [], set(), Counter()
    for c in sorted(current, key=lambda c: c["id"]):
        text = c["chunk_text"]
        if not text.endswith(c["text"]):
            sys.exit(f"{c['id']}: chunk_text does not end with the sentence text")
        if norm(text) in seen:
            why["duplicate text"] += 1
            continue
        seen.add(norm(text))
        sites = claim_sites(text)
        if not sites:
            why["no claim site"] += 1
            continue
        if len(sites) > 1:
            why["more than one claim site"] += 1
            continue
        rule, start, end, new = sites[0]
        if start < len(text) - len(c["text"]):
            why["claim site in the heading path"] += 1
            continue
        if new is None:
            why["duration of 1 (plural would change)"] += 1
            continue
        rewrite = text[:start] + new + text[end:]
        if norm(rewrite) in existing:
            why["rewrite equals an existing chunk"] += 1
            continue
        out.append({"source_chunk": c["id"], "doc": c["doc"], "rule": rule, "original_span": text[start:end],
                    "new_span": new, "text_original": text, "text_rewrite": rewrite})
    return out, why, len(current)


def cmd_plan(args):
    pool, why, n = eligible_rewrites()
    print(f"current chunks: {n}; eligible for one mechanical rewrite: {len(pool)}")
    print("  by rule:", dict(sorted(Counter(r["rule"] for r in pool).items())))
    print("  by document:", dict(sorted(Counter(r["doc"] for r in pool).items())))
    print("  left out:", dict(sorted(why.items())))
    print("Nothing was written.")


def cmd_generate(args):
    if not args.test_batches_labeled:
        sys.exit("refused: pass --test-batches-labeled once both test batches are labeled and the shortfall is known")
    if args.shortfall < 1:
        sys.exit("--shortfall must be at least 1")
    key_path = os.path.join(KEYS, "synthetic_contradictions.csv")
    batch_path = os.path.join(args.out_dir, "batch_synth.csv")
    existing = [p for p in (key_path, batch_path) if os.path.exists(p)]
    if existing:
        sys.exit("already generated; not regenerated: " + ", ".join(existing))
    pool, why, _ = eligible_rewrites()
    seed = f"synthetic_contradictions:{args.seed}"
    rng = random.Random(seed)
    rng.shuffle(pool)
    n = min(2 * args.shortfall, len(pool))
    rows = []
    for position, r in enumerate(pool[:n], start=1):
        side = rng.choice("AB")
        rows.append({**r, "item_id": f"cand-{FIRST_ID + position - 1}", "position": position, "rewrite_side": side,
                     "effective_date": EFFECTIVE_DATE, "synthetic": "true"})
    blind = list(rows)
    rng.shuffle(blind)
    with open(batch_path, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["pair_id", "sentence_a", "sentence_b"])
        for r in blind:
            a, b = (r["text_rewrite"], r["text_original"]) if r["rewrite_side"] == "A" else (r["text_original"], r["text_rewrite"])
            w.writerow([r["item_id"], a, b])
    write_csv(key_path, rows, ["item_id", "position", "source_chunk", "doc", "rule", "original_span", "new_span",
                               "rewrite_side", "effective_date", "synthetic", "text_original", "text_rewrite"])
    with open(batch_path, "rb") as f:
        batch_sha = hashlib.sha256(f.read()).hexdigest()
    meta = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed,
            "shortfall": args.shortfall, "pool": len(pool), "generated": n, "left_out": dict(sorted(why.items())),
            "by_rule": dict(sorted(Counter(r["rule"] for r in rows).items())), "effective_date": EFFECTIVE_DATE,
            "batch": {"path": os.path.abspath(batch_path), "sha256": batch_sha},
            "use": "the first `shortfall` pairs, by position, that the reference labeler labels Contradiction"}
    with open(os.path.join(KEYS, "synthetic_contradictions_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"{n} synthetic pairs (pool {len(pool)}, shortfall {args.shortfall}) -> {batch_path}")
    print(f"key (never shown to the labeler): {os.path.relpath(key_path, ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    g = sub.add_parser("generate")
    g.add_argument("--shortfall", type=int, required=True, help="30 minus the confirmed real contradictions")
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--out-dir", required=True, help="folder the blind labeling session works in")
    g.add_argument("--test-batches-labeled", action="store_true",
                   help="confirms both test batches are labeled and the shortfall is known")
    args = ap.parse_args()
    (cmd_plan if args.cmd == "plan" else cmd_generate)(args)


if __name__ == "__main__":
    main()
