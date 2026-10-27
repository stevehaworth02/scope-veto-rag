#!/usr/bin/env python
"""C1 (NLI contradiction filter, pre-registration 4.2) on the DEV slice only.

    python scripts/c1_dev.py --labels eval/cache/ai_labels_dev.csv --out data/results/c1_dev

Scores every dev pair the frozen annotator labeled Exception or Contradiction
with both DeBERTa-v3-large checkpoints, both directions (A as premise, then B),
argmax rule: a direction is flagged when argmax is contradiction, and a pair
when either direction is. Reports flag rates with exact Clopper-Pearson 95% CIs
by AI label, by organization, and by within-organization vs archived-vs-current.

Guard (3.6 / 5): every item is checked against eval/keys/split.csv and the run
aborts if any item is not in the dev split. The AI labels are not yet
validated by a human; every table says so.

Outputs
    <out>/pairs_scored.csv   per pair and checkpoint: probabilities both directions, flags
    <out>/summary.csv        rates and CIs per (checkpoint, group)
    <out>/run_info.json      checkpoints, revisions, device, label-file sha256, split seed
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "data"))
from labeling import read_csv, read_labels, key  # noqa: E402
import nli_premise_check as nli  # noqa: E402

CHECKPOINTS = ["cross-encoder/nli-deberta-v3-large", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"]
NOTE = "dev split, AI labels not yet validated"


def org_of(doc):
    return "walmart" if doc.startswith("walmart") else "bobs" if doc.startswith("bobs") else doc.split(":")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=os.path.join(ROOT, "eval", "cache", "ai_labels_dev.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "results", "c1_dev"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    split = {r["item_id"]: r["split"] for r in read_csv(os.path.join(ROOT, "eval", "keys", "split.csv"))}
    split_meta = json.load(open(os.path.join(ROOT, "eval", "keys", "split_meta.json"), encoding="utf-8"))
    cands = {r["item_id"]: r for r in read_csv(os.path.join(ROOT, "eval", "keys", "candidates.csv"))}
    labels = read_labels(args.labels)

    # ---- guard: dev items only
    not_dev = [i for i in labels if split.get(i) != "dev"]
    if not_dev:
        sys.exit(f"REFUSED: {len(not_dev)} labeled items are not in the dev split (e.g. {not_dev[:5]}); "
                 f"C1 never runs on test items before the test run (pre-registration 3.6).")

    rows = []
    for item_id, (lab, side, _note) in sorted(labels.items()):
        if lab not in ("Exception", "Contradiction"):
            continue
        c = cands[item_id]
        rows.append({"item_id": item_id, "ai_label": key(lab, side), "label_group": lab,
                     "org": org_of(c["doc_a"]), "kind": c["candidate_kind"],
                     "_a": c["text_a"], "_b": c["text_b"]})
    print(f"dev pairs labeled Exception or Contradiction: {len(rows)} of {len(labels)} labeled ({NOTE})")

    os.makedirs(args.out, exist_ok=True)
    scored, model_info = [], []
    for name in CHECKPOINTS:
        clf = nli.StubClassifier(name) if args.dry_run else nli.HFClassifier(name, args.device, 512)
        print(f"scoring with {name} on {clf.device} ...", flush=True)
        n = len(rows)
        premises = [r["_a"] for r in rows] + [r["_b"] for r in rows]
        hypotheses = [r["_b"] for r in rows] + [r["_a"] for r in rows]
        probs = clf.predict(premises, hypotheses, args.batch_size)
        for r, p_ab, p_ba in zip(rows, probs[:n], probs[n:]):
            f_ab, f_ba = nli.is_flagged(p_ab, None), nli.is_flagged(p_ba, None)
            scored.append({"model": clf.name, "item_id": r["item_id"], "ai_label": r["ai_label"],
                           "label_group": r["label_group"], "org": r["org"], "kind": r["kind"],
                           "p_con_ab": round(p_ab["contradiction"], 4), "p_con_ba": round(p_ba["contradiction"], 4),
                           "argmax_ab": max(p_ab, key=p_ab.get), "argmax_ba": max(p_ba, key=p_ba.get),
                           "flag_ab": int(f_ab), "flag_ba": int(f_ba), "flag_either": int(f_ab or f_ba),
                           "flag_both": int(f_ab and f_ba)})
        model_info.append({"name": clf.name, "revision": clf.revision, "device": clf.device})

    # ---- summary
    groups = defaultdict(list)
    for s in scored:
        groups[(s["model"], s["label_group"], "all")].append(s)
        groups[(s["model"], s["label_group"], f"org={s['org']}")].append(s)
        groups[(s["model"], s["label_group"], f"kind={s['kind']}")].append(s)
    summary = []
    for (model, lab, grp) in sorted(groups):
        ss = groups[(model, lab, grp)]
        k = sum(s["flag_either"] for s in ss)
        lo, hi = nli.clopper_pearson(k, len(ss))
        summary.append({"model": model, "ai_label": lab, "group": grp, "n": len(ss), "flag_either": k,
                        "flag_either_rate": round(k / len(ss), 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                        "flag_both": sum(s["flag_both"] for s in ss), "note": NOTE})

    with open(os.path.join(args.out, "pairs_scored.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scored[0].keys()), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(scored)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(summary)
    with open(args.labels, "rb") as f:
        labels_sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": model_info,
                   "labels_file": os.path.relpath(args.labels, ROOT).replace("\\", "/"), "labels_sha256": labels_sha,
                   "split": {"seed": split_meta["seed"], "dev_fraction": split_meta["dev_fraction"], "slice": "dev"},
                   "flag_rule": "argmax, either direction", "n_pairs": len(rows), "note": NOTE}, f, indent=1)
        f.write("\n")

    print(f"\n{NOTE}\n{'model':<58}{'label':<15}{'group':<28}{'n':>6}{'flag':>6}{'rate':>7}  95% CI")
    for s in summary:
        print(f"{s['model']:<58}{s['ai_label']:<15}{s['group']:<28}{s['n']:>6}{s['flag_either']:>6}"
              f"{s['flag_either_rate']:>7.2f}  [{s['ci95_lo']:.2f}, {s['ci95_hi']:.2f}]")
    print(f"\nwrote {os.path.relpath(args.out, ROOT)}/pairs_scored.csv, summary.csv, run_info.json")


if __name__ == "__main__":
    main()
