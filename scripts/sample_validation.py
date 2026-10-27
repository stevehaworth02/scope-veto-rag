#!/usr/bin/env python
"""Draw the seeded validation sample (pre-registration 3.4) and export blind
labeling sheets.

    python scripts/sample_validation.py --items eval/keys/candidates_items.csv \
        --labels eval/cache/ai_labels_candidates.csv --seed 20261023 \
        --fraction 0.25 --no-conflict-extra 30 --dev-subset 15

Strata: domain x item type, where the item type is the AI label (Exception,
Contradiction, Restatement) because the eval items are defined by those labels.
Within each stratum ceil(fraction * n) items are drawn with
random.Random(seed). In addition, --no-conflict-extra candidates the AI labeled
"No conflict" are drawn (seeded, stratified by domain) so that what the
annotator misses can be estimated. Without --labels, item_type from the items
file is used and no extra No-conflict draw is made.

Writes
    eval/validation_blind.csv            Steven's blind sheet (item_id, text_a, text_b, your_label,
                                         narrower_side, note), shuffled; for items the AI labeled
                                         Exception, Steven also writes the question and answer key
                                         in eval/validation_questions_blind.csv (item_id, text_a,
                                         text_b, question, answer_key) without seeing the AI's
    eval/dev_part1_blind.csv             Dev's optional Part 1 sheet: --dev-subset items from the
                                         validation sample, same seed
    eval/keys/validation_sample.csv      item_id, domain, stratum, source (main|no_conflict_extra)
    eval/keys/validation_sample_seed.txt the draw parameters
Item ids must not encode the item type.
"""
import argparse
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import BLIND_COLUMNS, read_csv, read_labels, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True, help="items file: item_id, domain, text_a, text_b [, item_type]")
    ap.add_argument("--labels", help="AI label file; item type = AI label")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fraction", type=float, default=0.25)
    ap.add_argument("--no-conflict-extra", type=int, default=30)
    ap.add_argument("--screener", help="screener output (eval/cache/screen_<tag>.csv); under cost option (b) half of "
                                       "the No-conflict extra items are drawn from screener rejects")
    ap.add_argument("--dev-subset", type=int, default=15)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "eval"))
    args = ap.parse_args()

    items = read_csv(args.items)
    labels = read_labels(args.labels) if args.labels else None
    rng = random.Random(args.seed)

    rejects = {}
    if args.screener:
        rejects = {r["item_id"]: r for r in read_csv(args.screener) if r.get("decision") == "clearly_no_conflict"}
    strata, no_conflict, reject_pool = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in items:
        if r["item_id"] in rejects:
            reject_pool[r["domain"]].append(r)
            continue
        if labels is not None:
            if r["item_id"] not in labels:
                continue
            lab = labels[r["item_id"]][0]
            if lab == "No conflict":
                no_conflict[r["domain"]].append(r)
                continue
            r["stratum"] = f"{r['domain']}/{lab}"
        else:
            r["stratum"] = f"{r['domain']}/{r.get('item_type', '')}"
        strata[r["stratum"]].append(r)

    sample = []
    for k in sorted(strata):
        rows = sorted(strata[k], key=lambda r: r["item_id"])
        n = math.ceil(args.fraction * len(rows))
        for r in rng.sample(rows, n):
            r["source"] = "main"
            sample.append(r)
        print(f"  stratum {k}: {n}/{len(rows)}")
    def draw_extra(pool, want, label, source):
        pool_n = sum(len(v) for v in pool.values())
        want = min(want, pool_n)
        for d in sorted(pool):
            rows = sorted(pool[d], key=lambda r: r["item_id"])
            n = round(want * len(rows) / pool_n) if pool_n else 0
            for r in rng.sample(rows, min(n, len(rows))):
                r["stratum"], r["source"] = f"{d}/{label}", source
                sample.append(r)
            print(f"  {label}, {d}: {min(n, len(rows))}/{len(rows)}")

    if labels is not None and args.no_conflict_extra:
        if rejects:
            half = args.no_conflict_extra // 2
            draw_extra(reject_pool, half, "screener reject (extra)", "screener_reject_extra")
            draw_extra(no_conflict, args.no_conflict_extra - half, "No conflict (extra)", "no_conflict_extra")
        else:
            draw_extra(no_conflict, args.no_conflict_extra, "No conflict (extra)", "no_conflict_extra")

    sample.sort(key=lambda r: r["item_id"])
    rng.shuffle(sample)
    dev = rng.sample(sample, min(args.dev_subset, len(sample)))
    exc = [r for r in sample if labels is not None and labels[r["item_id"]][0] == "Exception"]

    os.makedirs(os.path.join(args.out_dir, "keys"), exist_ok=True)
    write_csv(os.path.join(args.out_dir, "validation_blind.csv"), sample, BLIND_COLUMNS)
    write_csv(os.path.join(args.out_dir, "validation_questions_blind.csv"), exc,
              ["item_id", "text_a", "text_b", "question", "answer_key"])
    write_csv(os.path.join(args.out_dir, "dev_part1_blind.csv"), dev, BLIND_COLUMNS)
    write_csv(os.path.join(args.out_dir, "keys", "validation_sample.csv"), sample,
              ["item_id", "domain", "stratum", "source"])
    with open(os.path.join(args.out_dir, "keys", "validation_sample_seed.txt"), "w") as f:
        f.write(f"seed={args.seed}\nfraction={args.fraction}\nno_conflict_extra={args.no_conflict_extra}\n"
                f"dev_subset={args.dev_subset}\nitems_file={os.path.abspath(args.items)}\n"
                f"labels_file={os.path.abspath(args.labels) if args.labels else ''}\n"
                f"n_items={len(items)}\nn_sample={len(sample)}\n")
    print(f"validation sample: {len(sample)} items -> eval/validation_blind.csv "
          f"({len(exc)} AI-Exception items also in eval/validation_questions_blind.csv)")
    print(f"Dev Part 1 subset: {len(dev)} items -> eval/dev_part1_blind.csv")


if __name__ == "__main__":
    main()
