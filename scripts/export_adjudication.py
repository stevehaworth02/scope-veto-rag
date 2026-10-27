#!/usr/bin/env python
"""Dev's adjudication sheet (pre-registration 3.4, Part 2), and the gold labels
written back from it.

Export every disagreement between the AI labels and Steven's labels:
    python scripts/export_adjudication.py export --ai eval/cache/ai_labels.csv \
        --human eval/validation_steven.csv --items eval/keys/test_items.csv --seed 20261023

    -> eval/adjudication_sheet.csv   item_id, text_a, text_b, label_1, label_2, your_choice,
                                     correct_label, narrower_side, note
       label_1 / label_2 hold the two candidate labels in random order per row
       (seeded) and never say which is the AI's.
    -> eval/keys/adjudication_key.csv   item_id, label_1_source, label_2_source
       Dev never opens this file.

Resolve Dev's filled sheet into gold labels:
    python scripts/export_adjudication.py resolve --sheet eval/adjudication_sheet.csv \
        --key eval/keys/adjudication_key.csv --ai ... --human ... --out eval/gold_labels.csv

    your_choice 1 or 2 takes that candidate; "neither" takes correct_label plus
    narrower_side. Items on which AI and Steven agreed are carried into the gold
    file unchanged. Every gold row records its provenance (agreed, adjudicated:ai,
    adjudicated:human, adjudicated:neither).
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import (ADJUDICATION_COLUMNS, format_label, key, parse_label,  # noqa: E402
                      read_csv, read_labels, write_csv)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cmd_export(args):
    ai, hu = read_labels(args.ai), read_labels(args.human)
    items = {r["item_id"]: r for r in read_csv(args.items)}
    shared = sorted(set(ai) & set(hu))
    rng = random.Random(args.seed)
    sheet, keyrows = [], []
    for i in shared:
        if key(*ai[i][:2]) == key(*hu[i][:2]):
            continue
        cands = [("ai", format_label(*ai[i][:2])), ("human", format_label(*hu[i][:2]))]
        rng.shuffle(cands)
        it = items.get(i)
        if it is None:
            sys.exit(f"{i}: not in items file")
        sheet.append({"item_id": i, "text_a": it["text_a"], "text_b": it["text_b"],
                      "label_1": cands[0][1], "label_2": cands[1][1]})
        keyrows.append({"item_id": i, "label_1_source": cands[0][0], "label_2_source": cands[1][0]})
    rng.shuffle(sheet)
    order = {r["item_id"]: n for n, r in enumerate(sheet)}
    keyrows.sort(key=lambda r: order[r["item_id"]])
    os.makedirs(os.path.join(os.path.dirname(args.sheet), "keys"), exist_ok=True)
    write_csv(args.sheet, sheet, ADJUDICATION_COLUMNS)
    write_csv(args.key, keyrows, ["item_id", "label_1_source", "label_2_source"])
    print(f"{len(shared)} items labeled by both; {len(sheet)} disagreements -> {os.path.relpath(args.sheet, ROOT)}")
    print(f"key (Dev never opens): {os.path.relpath(args.key, ROOT)}")


def cmd_resolve(args):
    ai, hu = read_labels(args.ai), read_labels(args.human)
    keymap = {r["item_id"]: r for r in read_csv(args.key)}
    gold, problems = [], []
    for r in read_csv(args.sheet):
        i = r["item_id"]
        choice = (r.get("your_choice") or "").strip().lower()
        k = keymap.get(i)
        if k is None:
            problems.append(f"{i}: not in key file")
            continue
        if choice in ("1", "2"):
            label = r["label_1"] if choice == "1" else r["label_2"]
            src = k["label_1_source"] if choice == "1" else k["label_2_source"]
            try:
                name, side = parse_label(label)
            except ValueError as e:
                problems.append(f"{i}: {e}")
                continue
            gold.append({"item_id": i, "label": name, "narrower_side": side, "note": r.get("note", ""),
                         "provenance": f"adjudicated:{src}"})
        elif choice in ("neither", "n", "0", "3"):
            try:
                name, side = parse_label(r.get("correct_label", ""), r.get("narrower_side", ""))
            except ValueError as e:
                problems.append(f"{i}: {e}")
                continue
            if not name:
                problems.append(f"{i}: your_choice=neither but correct_label is blank")
                continue
            gold.append({"item_id": i, "label": name, "narrower_side": side, "note": r.get("note", ""),
                         "provenance": "adjudicated:neither"})
        else:
            problems.append(f"{i}: your_choice must be 1, 2 or neither (got {r.get('your_choice')!r})")
    adjudicated = {g["item_id"] for g in gold}
    for i in sorted(set(ai) & set(hu)):
        if i in adjudicated:
            continue
        if key(*ai[i][:2]) == key(*hu[i][:2]):
            gold.append({"item_id": i, "label": ai[i][0], "narrower_side": ai[i][1], "note": "", "provenance": "agreed"})
        else:
            problems.append(f"{i}: disagreement not on the adjudication sheet")
    if problems:
        print("PROBLEMS:", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        sys.exit(1)
    gold.sort(key=lambda g: g["item_id"])
    write_csv(args.out, gold, ["item_id", "label", "narrower_side", "note", "provenance"])
    from collections import Counter
    print(f"gold labels: {len(gold)} -> {os.path.relpath(args.out, ROOT)}")
    for p, n in sorted(Counter(g["provenance"] for g in gold).items()):
        print(f"  {p:<22} {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--ai", required=True)
    e.add_argument("--human", required=True)
    e.add_argument("--items", required=True)
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--sheet", default=os.path.join(ROOT, "eval", "adjudication_sheet.csv"))
    e.add_argument("--key", default=os.path.join(ROOT, "eval", "keys", "adjudication_key.csv"))
    r = sub.add_parser("resolve")
    r.add_argument("--sheet", default=os.path.join(ROOT, "eval", "adjudication_sheet.csv"))
    r.add_argument("--key", default=os.path.join(ROOT, "eval", "keys", "adjudication_key.csv"))
    r.add_argument("--ai", required=True)
    r.add_argument("--human", required=True)
    r.add_argument("--out", default=os.path.join(ROOT, "eval", "gold_labels.csv"))
    args = ap.parse_args()
    (cmd_export if args.cmd == "export" else cmd_resolve)(args)


if __name__ == "__main__":
    main()
