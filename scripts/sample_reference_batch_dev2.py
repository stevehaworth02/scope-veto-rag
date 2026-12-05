#!/usr/bin/env python
"""Second dev batch for the blind reference labeler (Dec 4, 2026), so that C2
revisions are judged on more confirmed dev pairs.

    python scripts/sample_reference_batch_dev2.py --seed 20261023 --out-dir <blind folder>

Frame: dev pairs whose first pass-1 annotation attempt returned a valid label,
minus the 165 validation pairs and minus every pair of batch_dev.

    120  annotator label Exception, within-organization pairs only
     40  annotator label Contradiction, all pairs

One generator, random.Random("reference_batches:dev2:<seed>"): Exception pairs
sampled from the pool sorted by item id, then Contradiction pairs, then shuffled.

Writes
    <out-dir>/batch_dev_2.csv                   pair_id, sentence_a, sentence_b only
    eval/keys/reference_batches_dev2.csv        same columns as reference_batches.csv. Never shown to the labeler.
    eval/keys/reference_batches_dev2_meta.json
The draw is made once.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import read_csv, read_labels, write_csv  # noqa: E402
from sample_validation import first_attempt_failures, sha256_file  # noqa: E402
from sample_reference_batches import write_batch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = os.path.join(ROOT, "eval", "keys")
DESIGN = [("Exception", True, 120), ("Contradiction", False, 40)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    key_path = os.path.join(KEYS, "reference_batches_dev2.csv")
    batch_path = os.path.join(args.out_dir, "batch_dev_2.csv")
    existing = [p for p in (key_path, batch_path) if os.path.exists(p)]
    if existing:
        sys.exit("already drawn; not redrawn: " + ", ".join(existing))

    split = {r["item_id"]: r for r in read_csv(os.path.join(KEYS, "split.csv"))}
    items = read_csv(os.path.join(KEYS, "candidates_items_dev.csv"))
    ids = {r["item_id"] for r in items}
    if any(split[i]["split"] != "dev" for i in ids):
        sys.exit("candidates_items_dev.csv holds items of another split")
    exclude = {r["item_id"] for r in read_csv(os.path.join(ROOT, "eval", "validation_items.csv"))}
    exclude |= {r["item_id"] for r in read_csv(os.path.join(KEYS, "reference_batches.csv"))}
    failed = first_attempt_failures(os.path.join(ROOT, "eval", "cache", "annotations.jsonl"), ids)
    labels = read_labels(os.path.join(ROOT, "eval", "cache", "ai_labels_dev.csv"))
    seed_str = f"reference_batches:dev2:{args.seed}"
    rng = random.Random(seed_str)
    sample, pools = [], {}
    for label, within_only, n in DESIGN:
        pool = []
        for r in sorted(items, key=lambda r: r["item_id"]):
            i = r["item_id"]
            if i in failed or i in exclude or i not in labels or labels[i][0] != label:
                continue
            org, kind = split[i]["stratum"].split("/")
            if within_only and kind != "within_organization":
                continue
            pool.append({**r, "split": "dev", "organization": org, "candidate_kind": kind, "stratum": label})
        if len(pool) < n:
            sys.exit(f"dev/{label}: only {len(pool)} pairs, {n} needed")
        pools[label] = len(pool)
        sample += rng.sample(pool, n)
        print(f"  dev {label:<14} {n}/{len(pool)}" + ("  (within-organization only)" if within_only else ""))
    rng.shuffle(sample)
    if len({r["item_id"] for r in sample}) != len(sample) or any(r["item_id"] in exclude for r in sample):
        sys.exit("duplicate or already-drawn pair")
    write_batch(batch_path, sample)
    write_csv(key_path, [{**r, "batch": "batch_dev_2", "position": n} for n, r in enumerate(sample, start=1)],
              ["item_id", "split", "batch", "position", "organization", "candidate_kind", "stratum"])
    meta = {"purpose": "second dev batch for the blind reference labeler; used to judge C2 revisions on dev",
            "drawn_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed_str,
            "excluded_already_drawn_or_labeled": len(exclude), "first_attempt_failures_excluded": len(failed),
            "pool_sizes": pools, "drawn": {label: n for label, _, n in DESIGN},
            "batch": {"n": len(sample), "sha256": sha256_file(batch_path), "path": os.path.abspath(batch_path),
                      "by_kind": dict(sorted(Counter(f"{r['stratum']} | {r['organization']}/{r['candidate_kind']}" for r in sample).items()))}}
    with open(os.path.join(KEYS, "reference_batches_dev2_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"batch_dev_2: {len(sample)} pairs -> {batch_path}\nkey: {os.path.relpath(key_path, ROOT)}")


if __name__ == "__main__":
    main()
