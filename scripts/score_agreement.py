#!/usr/bin/env python
"""Agreement between any two label files (pre-registration 3.4).

    python scripts/score_agreement.py --a eval/cache/ai_labels.csv --b eval/validation_steven.csv \
        --items eval/keys/items.csv --name-a AI --name-b Steven

A match counts only when the label AND the narrower side both match
("Exception (A)" != "Exception (B)"). Reports Cohen's kappa over all shared
items, per-type accuracy (item_type from --items, or per label of file B
otherwise), and the confusion table. Items labeled in only one file are
listed and excluded.
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import cohen_kappa, key, read_csv, read_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="first label file (or filled blind sheet)")
    ap.add_argument("--b", required=True, help="second label file (or filled blind sheet)")
    ap.add_argument("--items", help="items file with item_type (and domain) for per-type accuracy")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    args = ap.parse_args()

    la, lb = read_labels(args.a), read_labels(args.b)
    shared = sorted(set(la) & set(lb))
    only_a, only_b = sorted(set(la) - set(lb)), sorted(set(lb) - set(la))
    if not shared:
        sys.exit("no items labeled in both files")
    ka = [key(*la[i][:2]) for i in shared]
    kb = [key(*lb[i][:2]) for i in shared]
    kappa, n, po = cohen_kappa(ka, kb)
    print(f"{args.name_a} vs {args.name_b}: n={n}  observed agreement={po:.3f}  Cohen's kappa={kappa:.3f}")
    if only_a or only_b:
        print(f"  excluded: {len(only_a)} only in {args.name_a}, {len(only_b)} only in {args.name_b}")

    types = {}
    if args.items:
        for r in read_csv(args.items):
            types[r["item_id"]] = r.get("item_type") or r.get("pair_type") or ""
    group_name = "item_type" if types else f"{args.name_b} label"
    groups = defaultdict(lambda: [0, 0])
    for i, a, b in zip(shared, ka, kb):
        g = types.get(i, "(unknown)") if types else b
        groups[g][1] += 1
        groups[g][0] += int(a == b)
    print(f"\nAccuracy by {group_name} (agreement = {args.name_a} matches {args.name_b}):")
    for g in sorted(groups):
        k_, n_ = groups[g]
        print(f"  {g:<24} {k_}/{n_} = {k_ / n_:.2f}")

    print("\nConfusion (rows = %s, cols = %s):" % (args.name_a, args.name_b))
    labels = sorted(set(ka) | set(kb))
    conf = Counter(zip(ka, kb))
    w = max(len(l) for l in labels) + 2
    print(" " * w + "".join(f"{l:>{w}}" for l in labels))
    for ra in labels:
        print(f"{ra:<{w}}" + "".join(f"{conf[(ra, cb)]:>{w}}" for cb in labels))

    dis = [i for i, a, b in zip(shared, ka, kb) if a != b]
    print(f"\nDisagreements ({len(dis)}): {', '.join(dis) or '-'}")


if __name__ == "__main__":
    main()
