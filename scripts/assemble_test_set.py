#!/usr/bin/env python
"""Assemble the test eval set from the blind reference labels (after the freeze of Dec 4, 2026).

    python scripts/assemble_test_set.py [--write]

Prints counts only: no item ids, labels or text. Runs no filter and no generator.

Sources (test split only)
    the 165-pair validation sample   eval/keys/validation_sample.csv, labels in eval/cache/claude_labels_validation.csv
    batch_test_1, batch_test_2       eval/keys/reference_batches.csv, labels in <blind done folder>/batch_test_N_labels.csv

Confirmed exception     the screener (Qwen) and the reference labeler (Fable) both say Exception, the pair
                        is within-organization, and Fable names a narrower side (A or B). Kept only if the
                        screener's pass-2 question and answer key exist and were written for the same
                        narrower side as Fable's.
Confirmed contradiction both say Contradiction.

Writes (with --write)
    eval/keys/test_eval_set.csv        item_id, type, source, org, kind, narrower, question, answer_key
    eval/keys/test_eval_set_meta.json  the counts printed here
    <blind folder>/batch_keys.csv      pair_id, sentence_a, sentence_b, question, answer_key (confirmed exceptions, shuffled)
    eval/cache/claude_validation/batch_test_N_labels.csv   copies of the label files
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = os.path.join(ROOT, "eval", "keys")
CACHE = os.path.join(ROOT, "eval", "cache")
DESKTOP = os.path.join(os.path.expanduser("~"), "Desktop")   # the blind labeling folders are outside the repository
DONE = os.path.join(DESKTOP, "blind_validation_done")
BLIND = os.path.join(DESKTOP, "blind_validation")
SEED = 20261023
MIN_EXC, MIN_CON = 60, 30


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def side_of(value):
    v = (value or "").strip().upper()
    return v if v in ("A", "B") else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    split = {r["item_id"]: r for r in read_csv(os.path.join(KEYS, "split.csv"))}
    qwen = {r["item_id"]: r for r in read_csv(os.path.join(CACHE, "ai_labels_test.csv"))}
    counts = {}

    # screened strata and reference labels, per source
    sources = {}   # name -> (strata {id: (stratum, kind)}, labels {id: (label, side)})
    strata = {r["item_id"]: (r["stratum"], r["candidate_kind"])
              for r in read_csv(os.path.join(KEYS, "validation_sample.csv"))}
    labels = {r["item_id"]: (r["label"].strip(), side_of(r["narrower_side"]))
              for r in read_csv(os.path.join(CACHE, "claude_labels_validation.csv"))}
    sources["validation_165"] = (strata, labels)
    ref = [r for r in read_csv(os.path.join(KEYS, "reference_batches.csv")) if r["split"] == "test"]
    for name in ("batch_test_1", "batch_test_2"):
        strata = {r["item_id"]: (r["stratum"], r["candidate_kind"]) for r in ref if r["batch"] == name}
        sent = [r["pair_id"] for r in read_csv(os.path.join(DONE, name + ".csv"))]
        rows = read_csv(os.path.join(DONE, name + "_labels.csv"))
        ids = [r["pair_id"].strip() for r in rows]
        dup = sum(n - 1 for n in Counter(ids).values() if n > 1)
        check = {"pairs_sent": len(sent), "label_rows": len(rows), "distinct_labeled_ids": len(set(ids)),
                 "duplicate_rows": dup, "sent_not_labeled": len(set(sent) - set(ids)),
                 "labeled_not_sent": len(set(ids) - set(sent)), "sent_equals_key": set(sent) == set(strata),
                 "label_values": dict(sorted(Counter(r["label"].strip() for r in rows).items()))}
        conflicting = 0
        labels = {}
        for r in rows:
            v = (r["label"].strip(), side_of(r["narrower_side"]))
            i = r["pair_id"].strip()
            if i in labels and labels[i] != v:
                conflicting += 1
                continue                       # the first row for a pair is final
            labels.setdefault(i, v)
        check["duplicate_rows_with_a_different_label"] = conflicting
        counts[name + "_check"] = check
        sources[name] = (strata, {i: v for i, v in labels.items() if i in strata})

    items, funnel = [], Counter()
    seen = set()
    for name, (strata, labels) in sources.items():
        for i in sorted(strata):
            stratum, kind = strata[i]
            if split[i]["split"] != "test":
                sys.exit("a non-test item is in a test source")
            if i in seen:
                sys.exit("an item is in two sources")
            seen.add(i)
            if stratum not in ("Exception", "Contradiction"):
                continue
            funnel[f"{name}: screened {stratum}"] += 1
            if i not in labels:
                funnel[f"{name}: {stratum} without a reference label"] += 1
                continue
            lab, side = labels[i]
            if lab != stratum:
                continue
            if qwen[i]["label"] != stratum:
                sys.exit("stratum differs from the screener's label")
            funnel[f"{name}: both say {stratum}"] += 1
            org = split[i]["stratum"].split("/")[0]
            if stratum == "Contradiction":
                items.append({"item_id": i, "type": "contradiction", "source": name, "org": org, "kind": kind,
                              "narrower": "", "question": "", "answer_key": ""})
                continue
            if "within" not in kind:
                funnel["exception dropped: not within-organization"] += 1
                continue
            if not side:
                funnel["exception dropped: reference labeler gave no narrower side"] += 1
                continue
            q, k = qwen[i]["question"].strip(), qwen[i]["answer_key"].strip()
            if not q or not k:
                funnel["exception dropped: no pass-2 question or key"] += 1
                continue
            if side_of(qwen[i]["narrower_side"]) != side:
                funnel["exception dropped: pass-2 question written for the other narrower side"] += 1
                continue
            items.append({"item_id": i, "type": "exception", "source": name, "org": org, "kind": kind,
                          "narrower": side, "question": q, "answer_key": k})

    exc = [it for it in items if it["type"] == "exception"]
    con = [it for it in items if it["type"] == "contradiction"]
    counts["funnel"] = dict(sorted(funnel.items()))
    counts["confirmed_exceptions"] = {"n": len(exc), "minimum": MIN_EXC, "short_by": max(0, MIN_EXC - len(exc)),
                                      "by_source": dict(sorted(Counter(it["source"] for it in exc).items())),
                                      "by_org": dict(sorted(Counter(it["org"] for it in exc).items()))}
    counts["confirmed_contradictions"] = {"n": len(con), "minimum": MIN_CON, "short_by": max(0, MIN_CON - len(con)),
                                          "by_source": dict(sorted(Counter(it["source"] for it in con).items())),
                                          "by_kind": dict(sorted(Counter(it["kind"] for it in con).items()))}
    print(json.dumps(counts, indent=1))

    if not args.write:
        print("Nothing was written.")
        return
    out = os.path.join(KEYS, "test_eval_set.csv")
    batch = os.path.join(BLIND, "batch_keys.csv")
    for p in (out, batch):
        if os.path.exists(p):
            sys.exit(f"already written; not rewritten: {p}")
    for name in ("batch_test_1", "batch_test_2"):
        shutil.copyfile(os.path.join(DONE, name + "_labels.csv"), os.path.join(CACHE, "claude_validation", name + "_labels.csv"))
    cols = ["item_id", "type", "source", "org", "kind", "narrower", "question", "answer_key"]
    with open(out, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(items)
    text = {}
    want = {it["item_id"] for it in exc}
    with open(os.path.join(KEYS, "candidates.csv"), newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["item_id"] in want:
                text[r["item_id"]] = (r["text_a"], r["text_b"])
    order = sorted(exc, key=lambda it: it["item_id"])
    random.Random(f"batch_keys:{SEED}").shuffle(order)
    with open(batch, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["pair_id", "sentence_a", "sentence_b", "question", "answer_key"])
        for it in order:
            w.writerow([it["item_id"], text[it["item_id"]][0], text[it["item_id"]][1], it["question"], it["answer_key"]])
    with open(batch, "rb") as f:
        counts["batch_keys"] = {"path": batch, "rows": len(order), "sha256": hashlib.sha256(f.read()).hexdigest(),
                                "order_seed": f"batch_keys:{SEED}"}
    with open(os.path.join(KEYS, "test_eval_set_meta.json"), "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=1)
    print(f"wrote {os.path.relpath(out, ROOT)} ({len(items)} items) and {batch} ({len(order)} rows)")


if __name__ == "__main__":
    main()
