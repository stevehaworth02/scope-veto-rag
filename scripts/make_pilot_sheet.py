#!/usr/bin/env python
"""Build the blind pilot labeling sheet for calibration (pre-registration 3.4).

    python scripts/make_pilot_sheet.py --seed 20261023

Takes the 36 pilot pairs of data/premise_pairs_verbatim.csv (B05 is dropped:
it has no live source) using the text the verbatim run used (a_verbatim /
b_verbatim when filled, else the paraphrase). Shuffles them with the seed and
assigns opaque ids pilot-01..pilot-36, so neither the id nor the sheet reveals
pair type, narrowing, or source.

If eval/pilot_human_labels.csv already holds labels (a regeneration after a
chunker fix), the item_id -> pair_id mapping must be unchanged (checked against
eval/keys/pilot_key.csv); the labels, sides and notes are carried over
unchanged and the items whose text changed are listed.

Writes
    eval/pilot_human_labels.csv   blind sheet for Steven (item_id, text_a, text_b, your_label,
                                  narrower_side, note)
    eval/keys/pilot_key.csv       item_id -> pair_id, pair_type, narrowing, text_source
    eval/keys/pilot_items.csv     items file for the annotator and for scoring
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import BLIND_COLUMNS, read_csv, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--verbatim", default=os.path.join(ROOT, "data", "premise_pairs_verbatim.csv"))
    ap.add_argument("--pairs", default=os.path.join(ROOT, "data", "premise_pairs.csv"))
    args = ap.parse_args()

    verb = read_csv(args.verbatim)
    have = {r["pair_id"] for r in verb}
    rows = []
    for r in verb:
        rows.append({"pair_id": r["pair_id"], "domain": r["domain"], "pair_type": r["pair_type"],
                     "narrowing": r["narrowing"],
                     "text_a": r["a_verbatim"].strip() or r["a_paraphrase"].strip(),
                     "text_b": r["b_verbatim"].strip() or r["b_paraphrase"].strip(),
                     "text_source": "verbatim" if r["a_verbatim"].strip() and r["b_verbatim"].strip()
                     else "mixed" if r["a_verbatim"].strip() or r["b_verbatim"].strip() else "paraphrase"})
    dropped = [r["pair_id"] for r in read_csv(args.pairs) if r["pair_id"] not in have]
    if len(rows) != 36:
        sys.exit(f"expected 36 pilot pairs, got {len(rows)}")
    print(f"dropped (no live source): {', '.join(dropped) or '-'}")
    rows.sort(key=lambda r: r["pair_id"])
    random.Random(args.seed).shuffle(rows)
    for n, r in enumerate(rows, 1):
        r["item_id"] = f"pilot-{n:02d}"
        r["item_type"] = r["pair_type"]

    os.makedirs(os.path.join(ROOT, "eval", "keys"), exist_ok=True)
    sheet = os.path.join(ROOT, "eval", "pilot_human_labels.csv")
    key_path = os.path.join(ROOT, "eval", "keys", "pilot_key.csv")
    if os.path.exists(sheet) and any(r.get("your_label") for r in read_csv(sheet)):
        old = {r["item_id"]: r for r in read_csv(sheet)}
        old_key = {r["item_id"]: r["pair_id"] for r in read_csv(key_path)} if os.path.exists(key_path) else {}
        bad = [r["item_id"] for r in rows if old_key.get(r["item_id"]) != r["pair_id"]]
        if bad:
            sys.exit(f"item_id -> pair_id mapping changed for {bad}; refusing to carry labels over")
        changed = []
        for r in rows:
            o = old[r["item_id"]]
            r["your_label"], r["narrower_side"], r["note"] = o["your_label"], o["narrower_side"], o["note"]
            if (o["text_a"], o["text_b"]) != (r["text_a"], r["text_b"]):
                changed.append(r["item_id"] + "".join(f".{s}" for s, k in (("A", "text_a"), ("B", "text_b")) if o[k] != r[k]))
        print(f"carried over {sum(1 for r in rows if r['your_label'])} existing labels; "
              f"text changed for {len(changed)} items: {', '.join(changed) or '-'}")
    write_csv(sheet, rows, BLIND_COLUMNS)
    write_csv(os.path.join(ROOT, "eval", "keys", "pilot_key.csv"), rows,
              ["item_id", "pair_id", "pair_type", "narrowing", "text_source"])
    write_csv(os.path.join(ROOT, "eval", "keys", "pilot_items.csv"), rows,
              ["item_id", "domain", "item_type", "text_a", "text_b"])
    print(f"wrote eval/pilot_human_labels.csv ({len(rows)} items, seed {args.seed}); key and items under eval/keys/")


if __name__ == "__main__":
    main()
