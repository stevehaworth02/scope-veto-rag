#!/usr/bin/env python
"""Final test eval set: apply the blind key check and the synthetic contradiction labels (rules logged Dec 4, 2026).

    python scripts/finalize_test_set.py [--write]

Prints counts only. Runs no filter and no generator.

Exception items   eval/keys/test_eval_set.csv rows of type exception, kept only if the key checker says
                  depends_on_exception = yes; where key_correct = no, the checker's corrected answer is the key.
Contradictions    the confirmed real pairs of eval/keys/test_eval_set.csv ("found"), plus the first
                  `shortfall` synthetic rewrites, by seeded position, that the reference labeler labeled
                  Contradiction ("synthetic").

Writes (with --write)
    eval/keys/test_eval_set_final.csv        item_id, type, source, org, kind, narrower, question, answer_key, key_source
    eval/keys/test_eval_set_final_meta.json
    eval/cache/claude_validation/batch_keys_check.csv, batch_synth_labels.csv   copies of the two check files
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = os.path.join(ROOT, "eval", "keys")
FABLE = os.path.join(ROOT, "eval", "cache", "claude_validation")
BLIND = os.path.join(os.path.expanduser("~"), "Desktop", "blind_validation")   # the blind labeling folder, outside the repository
MIN_EXC, MIN_CON = 60, 30


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def yn(v):
    v = (v or "").strip().lower()
    if v not in ("yes", "no"):
        sys.exit("a key-check cell is neither yes nor no")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    base = read_csv(os.path.join(KEYS, "test_eval_set.csv"))
    exc = [r for r in base if r["type"] == "exception"]
    found = [r for r in base if r["type"] == "contradiction"]
    check_rows = read_csv(os.path.join(BLIND, "batch_keys_check.csv"))
    check = {r["pair_id"].strip(): r for r in check_rows}
    if len(check_rows) != len(check) or set(check) != {r["item_id"] for r in exc}:
        sys.exit("batch_keys_check.csv does not hold exactly the exception items sent")
    counts = {"key_check": {"rows": len(check_rows),
                            "key_correct": dict(Counter(yn(r["key_correct"]) for r in check_rows)),
                            "depends_on_exception": dict(Counter(yn(r["depends_on_exception"]) for r in check_rows))}}
    out, dropped, corrected = [], 0, 0
    for r in exc:
        c = check[r["item_id"]]
        if yn(c["depends_on_exception"]) != "yes":
            dropped += 1
            continue
        row = dict(r, source="found", key_source="screener")
        if yn(c["key_correct"]) == "no":
            new = c["corrected_answer"].strip()
            if not new:
                sys.exit("a key marked wrong has no corrected answer")
            row["answer_key"], row["key_source"] = new, "key checker"
            corrected += 1
        out.append(row)
    n_exc = len(out)
    counts["exceptions"] = {"sent_to_key_check": len(exc), "dropped_answer_does_not_depend_on_exception": dropped,
                            "kept": n_exc, "keys_corrected_among_kept": corrected,
                            "minimum": MIN_EXC, "short_by": max(0, MIN_EXC - n_exc),
                            "by_org": dict(sorted(Counter(r["org"] for r in out).items()))}
    for r in found:
        out.append(dict(r, source="found", key_source=""))

    syn = sorted(read_csv(os.path.join(KEYS, "synthetic_contradictions.csv")), key=lambda r: int(r["position"]))
    lab_rows = read_csv(os.path.join(BLIND, "batch_synth_labels.csv"))
    lab = {r["pair_id"].strip(): r["label"].strip() for r in lab_rows}
    if len(lab_rows) != len(lab) or set(lab) != {r["item_id"] for r in syn}:
        sys.exit("batch_synth_labels.csv does not hold exactly the synthetic pairs sent")
    shortfall = max(0, MIN_CON - len(found))
    confirmed = [r for r in syn if lab[r["item_id"]] == "Contradiction"]
    used = confirmed[:shortfall]
    for r in used:
        out.append({"item_id": r["item_id"], "type": "contradiction", "source": "synthetic",
                    "org": "walmart" if r["doc"].startswith("walmart") else "bobs", "kind": "synthetic",
                    "narrower": "", "question": "", "answer_key": "", "key_source": ""})
    counts["contradictions"] = {"found": len(found), "shortfall": shortfall, "synthetic_sent": len(syn),
                                "synthetic_labels": dict(Counter(lab.values())), "synthetic_confirmed": len(confirmed),
                                "synthetic_used": len(used), "synthetic_used_by_rule": dict(Counter(r["rule"] for r in used)),
                                "total": len(found) + len(used), "minimum": MIN_CON,
                                "short_by": max(0, MIN_CON - len(found) - len(used))}
    print(json.dumps(counts, indent=1))
    if not args.write:
        print("Nothing was written.")
        return
    path = os.path.join(KEYS, "test_eval_set_final.csv")
    if os.path.exists(path):
        sys.exit(f"already written; not rewritten: {path}")
    for name in ("batch_keys_check.csv", "batch_synth_labels.csv"):
        shutil.copyfile(os.path.join(BLIND, name), os.path.join(FABLE, name))
    cols = ["item_id", "type", "source", "org", "kind", "narrower", "question", "answer_key", "key_source"]
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, quoting=csv.QUOTE_ALL, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    with open(path, "rb") as f:
        counts["sha256"] = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(KEYS, "test_eval_set_final_meta.json"), "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=1)
    print(f"wrote {os.path.relpath(path, ROOT)}: {len(out)} items")


if __name__ == "__main__":
    main()
