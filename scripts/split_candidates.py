#!/usr/bin/env python
"""Dev/test split of the candidate pairs (pre-registration 3.6).

    python scripts/split_candidates.py --seed 20261023 --dev-fraction 0.2

Every candidate pair goes to dev (20%) or test (80%) by a seeded shuffle within
each stratum, where a stratum is (organization, within-organization vs
archived-vs-current). Chunks may appear in both splits; only pairs are split.
C2 development uses dev items only; nothing in the pipeline (C1, C2,
generators) is ever run on a test item before the test run.

Writes
    eval/keys/split.csv                   item_id, split, stratum
    eval/keys/candidates_items_dev.csv    annotator input, dev pairs only
    eval/keys/candidates_items_test.csv   annotator input, test pairs only
    eval/keys/split_meta.json             seed, fraction, counts per stratum
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import read_csv, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = os.path.join(ROOT, "eval", "keys")


def org_of(doc):
    return "walmart" if doc.startswith("walmart") else "bobs" if doc.startswith("bobs") else doc.split(":")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dev-fraction", type=float, default=0.2)
    args = ap.parse_args()

    cands = read_csv(os.path.join(KEYS, "candidates.csv"))
    items = read_csv(os.path.join(KEYS, "candidates_items.csv"))
    item_cols = list(items[0].keys())
    strata = defaultdict(list)
    for c in cands:
        strata[(org_of(c["doc_a"]), c["candidate_kind"])].append(c["item_id"])

    rng = random.Random(args.seed)
    split = {}
    counts = {}
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        n_dev = round(len(ids) * args.dev_fraction)
        for i, item_id in enumerate(ids):
            split[item_id] = ("dev" if i < n_dev else "test", f"{key[0]}/{key[1]}")
        counts[f"{key[0]}/{key[1]}"] = {"n": len(ids), "dev": n_dev, "test": len(ids) - n_dev}

    rows = [{"item_id": i, "split": split[i][0], "stratum": split[i][1]} for i in sorted(split)]
    write_csv(os.path.join(KEYS, "split.csv"), rows, ["item_id", "split", "stratum"])
    dev = [it for it in items if split[it["item_id"]][0] == "dev"]
    test = [it for it in items if split[it["item_id"]][0] == "test"]
    write_csv(os.path.join(KEYS, "candidates_items_dev.csv"), dev, item_cols)
    write_csv(os.path.join(KEYS, "candidates_items_test.csv"), test, item_cols)
    meta = {"seed": args.seed, "dev_fraction": args.dev_fraction, "n_candidates": len(items),
            "n_dev": len(dev), "n_test": len(test), "strata": counts,
            "rule": "seeded shuffle within each (organization, within vs archived) stratum; chunks may appear in both splits"}
    with open(os.path.join(KEYS, "split_meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")
    print(f"{len(items)} candidates -> dev {len(dev)}, test {len(test)} (seed {args.seed})")
    for k, v in counts.items():
        print(f"  {k:<36} n={v['n']:>6}  dev={v['dev']:>5}  test={v['test']:>6}")
    print("wrote eval/keys/split.csv, candidates_items_dev.csv, candidates_items_test.csv, split_meta.json")


if __name__ == "__main__":
    main()
