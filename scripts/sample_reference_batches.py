#!/usr/bin/env python
"""Draw the screened candidates that go to the blind reference labeler
(pre-registration amendment of Dec 4, 2026: the reference labeler's blind label
is ground truth; the annotator's label only screens candidates).

    python scripts/sample_reference_batches.py --seed 20261023 --out-dir <folder outside the repo>

Frames: pairs whose FIRST pass-1 annotation attempt returned a valid label, minus
the 165 pairs of the validation sample (eval/validation_items.csv).

    test   250  annotator label Exception, within-organization pairs only
           120  annotator label Contradiction, all pairs
    dev     60  annotator label Exception, within-organization pairs only
            40  annotator label Contradiction, all pairs

Each split uses its own generator, random.Random("reference_batches:<split>:<seed>"):
the Exception pairs are sampled from the pool sorted by item id, then the
Contradiction pairs, then the split's pairs are shuffled. The shuffled test
pairs are cut into batch_test_1.csv (first 185) and batch_test_2.csv (other
185); the dev pairs are batch_dev.csv.

Writes
    <out-dir>/batch_test_1.csv, batch_test_2.csv, batch_dev.csv   pair_id, sentence_a, sentence_b only
    eval/keys/reference_batches.csv         item_id, split, batch, position, organization,
                                            candidate_kind, stratum. Never shown to the labeler.
    eval/keys/reference_batches_meta.json   seeds, pool sizes, counts, file hashes

The draw is made once: the script refuses to run when the key or a batch file exists.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import read_csv, read_labels, write_csv  # noqa: E402
from sample_validation import first_attempt_failures, sha256_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = os.path.join(ROOT, "eval", "keys")
DESIGN = {  # split -> [(annotator label, within-organization only, n)]
    "test": [("Exception", True, 250), ("Contradiction", False, 120)],
    "dev": [("Exception", True, 60), ("Contradiction", False, 40)],
}
TEST_BATCH = 185


def draw(split_name, seed, split, cache, exclude):
    items = read_csv(os.path.join(KEYS, f"candidates_items_{split_name}.csv"))
    ids = {r["item_id"] for r in items}
    if any(split[i]["split"] != split_name for i in ids):
        sys.exit(f"candidates_items_{split_name}.csv holds items of another split")
    failed = first_attempt_failures(cache, ids)
    labels = read_labels(os.path.join(ROOT, "eval", "cache", f"ai_labels_{split_name}.csv"))
    seed_str = f"reference_batches:{split_name}:{seed}"
    rng = random.Random(seed_str)
    sample, pools = [], {}
    for label, within_only, n in DESIGN[split_name]:
        pool = []
        for r in sorted(items, key=lambda r: r["item_id"]):
            i = r["item_id"]
            if i in failed or i in exclude or i not in labels or labels[i][0] != label:
                continue
            org, kind = split[i]["stratum"].split("/")
            if within_only and kind != "within_organization":
                continue
            pool.append({**r, "split": split_name, "organization": org, "candidate_kind": kind, "stratum": label})
        if len(pool) < n:
            sys.exit(f"{split_name}/{label}: only {len(pool)} pairs, {n} needed")
        pools[label] = len(pool)
        sample += rng.sample(pool, n)
        print(f"  {split_name:<5} {label:<14} {n}/{len(pool)}" + ("  (within-organization only)" if within_only else ""))
    rng.shuffle(sample)
    return sample, {"seed": seed_str, "n_items": len(items), "first_attempt_failures_excluded": len(failed),
                    "pool_sizes": pools, "drawn": {label: n for label, _, n in DESIGN[split_name]}}


def write_batch(path, rows):
    with open(path, "x", newline="", encoding="utf-8") as f:   # "x": never overwrite
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["pair_id", "sentence_a", "sentence_b"])
        for r in rows:
            w.writerow([r["item_id"], r["text_a"], r["text_b"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True, help="folder the blind labeling session works in")
    args = ap.parse_args()

    key_path = os.path.join(KEYS, "reference_batches.csv")
    batches = {name: os.path.join(args.out_dir, f"{name}.csv") for name in ("batch_test_1", "batch_test_2", "batch_dev")}
    existing = [p for p in [key_path] + list(batches.values()) if os.path.exists(p)]
    if existing:
        sys.exit("already drawn; not redrawn: " + ", ".join(existing))

    split = {r["item_id"]: r for r in read_csv(os.path.join(KEYS, "split.csv"))}
    cache = os.path.join(ROOT, "eval", "cache", "annotations.jsonl")
    exclude = {r["item_id"] for r in read_csv(os.path.join(ROOT, "eval", "validation_items.csv"))}
    test, test_meta = draw("test", args.seed, split, cache, exclude)
    dev, dev_meta = draw("dev", args.seed, split, cache, exclude)

    parts = {"batch_test_1": test[:TEST_BATCH], "batch_test_2": test[TEST_BATCH:], "batch_dev": dev}
    keyrows = []
    for name, rows in parts.items():
        write_batch(batches[name], rows)
        for n, r in enumerate(rows, start=1):
            keyrows.append({**r, "batch": name, "position": n})
        print(f"{name}: {len(rows)} pairs -> {batches[name]}")
    if len({r["item_id"] for r in keyrows}) != len(keyrows) or any(r["item_id"] in exclude for r in keyrows):
        sys.exit("duplicate or already-labeled pair in the batches")
    write_csv(key_path, keyrows, ["item_id", "split", "batch", "position", "organization", "candidate_kind", "stratum"])
    meta = {
        "purpose": "screened candidates for the blind reference labeler (pre-registration amendment of Dec 4, 2026)",
        "drawn_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "excluded_already_labeled": len(exclude),
        "test": test_meta, "dev": dev_meta,
        "batches": {name: {"n": len(rows), "sha256": sha256_file(batches[name]),
                           "by_stratum": dict(sorted(Counter(r["stratum"] for r in rows).items())),
                           "by_kind": dict(sorted(Counter(f"{r['stratum']} | {r['organization']}/{r['candidate_kind']}"
                                                          for r in rows).items()))}
                    for name, rows in parts.items()},
        "out_dir": os.path.abspath(args.out_dir),
    }
    with open(os.path.join(KEYS, "reference_batches_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"key (never shown to the labeler): {os.path.relpath(key_path, ROOT)}")


if __name__ == "__main__":
    main()
