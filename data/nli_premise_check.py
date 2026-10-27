#!/usr/bin/env python3
"""Test 1 premise check: does an off-the-shelf DeBERTa-v3-large NLI model
label rule/exception pairs as contradictions?

Every pair runs in both directions (A as premise, then B as premise) through
each checkpoint. Outputs per-pair probabilities, a summary by pair type with
exact (Clopper-Pearson) 95% CIs, and a run_info.json for reproducibility.

Setup:
    pip install torch transformers sentencepiece protobuf

Run:
    python nli_premise_check.py --pairs premise_pairs.csv --out results/premise_check

Check the I/O without downloading anything:
    python nli_premise_check.py --pairs premise_pairs.csv --out /tmp/pc --dry-run

Text used for each side: the *_verbatim column if filled, else *_paraphrase.
Flag rule: a direction is flagged when argmax is contradiction, or when
p(contradiction) >= --threshold if a threshold is given.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone

DEFAULT_MODELS = [
    "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "cross-encoder/nli-deberta-v3-large",
]

LABEL_ALIASES = {
    "entailment": "entailment",
    "entail": "entailment",
    "neutral": "neutral",
    "contradiction": "contradiction",
    "contradict": "contradiction",
}
NLI_LABELS = ("entailment", "neutral", "contradiction")
REQUIRED_COLUMNS = {
    "pair_id", "domain", "pair_type", "narrowing", "narrower",
    "a_paraphrase", "b_paraphrase", "a_verbatim", "b_verbatim",
}


# ---------------------------------------------------------------- data

def load_pairs(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            sys.exit(f"{path} is missing columns: {sorted(missing)}")
        rows = list(reader)

    seen = set()
    for r in rows:
        pid = r["pair_id"].strip()
        if pid in seen:
            sys.exit(f"duplicate pair_id: {pid}")
        seen.add(pid)
        a_v, b_v = r["a_verbatim"].strip(), r["b_verbatim"].strip()
        r["_a"] = a_v or r["a_paraphrase"].strip()
        r["_b"] = b_v or r["b_paraphrase"].strip()
        if not r["_a"] or not r["_b"]:
            sys.exit(f"{pid}: empty text on one side")
        r["_text_source"] = (
            "verbatim" if a_v and b_v else "mixed" if a_v or b_v else "paraphrase"
        )
    return rows


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


# ---------------------------------------------------------------- models

class HFClassifier:
    def __init__(self, name, device, max_length):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.name = name
        self.max_length = max_length
        self.device = self._pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name)
        self.model.to(self.device).eval()

        id2label = self.model.config.id2label
        self.labels = [LABEL_ALIASES.get(str(id2label[i]).lower()) for i in range(len(id2label))]
        if sorted(l for l in self.labels if l) != sorted(NLI_LABELS) or len(self.labels) != 3:
            sys.exit(
                f"{name} does not expose a 3-way entailment/neutral/contradiction head "
                f"(id2label = {id2label}). A 2-way checkpoint cannot separate neutral "
                f"from contradiction, so it is not usable here."
            )
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def _pick_device(self, device):
        torch = self.torch
        if device != "auto":
            return device
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def predict(self, premises, hypotheses, batch_size):
        torch = self.torch
        out = []
        for i in range(0, len(premises), batch_size):
            enc = self.tok(
                premises[i:i + batch_size],
                hypotheses[i:i + batch_size],
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().tolist()
            for p in probs:
                out.append({self.labels[j]: p[j] for j in range(3)})
        return out


class StubClassifier:
    """Deterministic fake probabilities, for testing the pipeline offline."""

    def __init__(self, name):
        self.name = f"dry-run:{name}"
        self.revision = "dry-run"
        self.device = "none"

    def predict(self, premises, hypotheses, batch_size):
        out = []
        for p, h in zip(premises, hypotheses):
            d = hashlib.sha256(f"{p}\x00{h}".encode()).digest()
            raw = [d[0] + 1, d[1] + 1, d[2] + 1]
            s = sum(raw)
            out.append({lab: x / s for lab, x in zip(NLI_LABELS, raw)})
        return out


# ---------------------------------------------------------------- stats

def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k, n, alpha=0.05):
    """Exact binomial CI by bisection on the binomial CDF."""
    if n == 0:
        return (float("nan"), float("nan"))

    def solve(f, target):
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid) < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p), alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: -binom_cdf(k, n, p), -alpha / 2)
    return (lower, upper)


# ---------------------------------------------------------------- scoring

def is_flagged(probs, threshold):
    if threshold is None:
        return max(probs, key=probs.get) == "contradiction"
    return probs["contradiction"] >= threshold


def score(rows, clf, batch_size, threshold):
    n = len(rows)
    premises = [r["_a"] for r in rows] + [r["_b"] for r in rows]
    hypotheses = [r["_b"] for r in rows] + [r["_a"] for r in rows]
    probs = clf.predict(premises, hypotheses, batch_size)
    ab, ba = probs[:n], probs[n:]

    scored = []
    for r, p_ab, p_ba in zip(rows, ab, ba):
        f_ab, f_ba = is_flagged(p_ab, threshold), is_flagged(p_ba, threshold)
        rec = {
            "model": clf.name,
            "pair_id": r["pair_id"],
            "domain": r["domain"],
            "pair_type": r["pair_type"],
            "narrowing": r["narrowing"],
            "narrower": r["narrower"],
            "text_source": r["_text_source"],
        }
        for tag, p in (("ab", p_ab), ("ba", p_ba)):
            rec[f"{tag}_label"] = max(p, key=p.get)
            for lab in NLI_LABELS:
                rec[f"{tag}_p_{lab[:3]}"] = round(p[lab], 4)
        rec.update({
            "flag_ab": int(f_ab),
            "flag_ba": int(f_ba),
            "flag_either": int(f_ab or f_ba),
            "flag_both": int(f_ab and f_ba),
            "max_p_con": round(max(p_ab["contradiction"], p_ba["contradiction"]), 4),
        })
        scored.append(rec)
    return scored


def summarize(scored):
    groups = defaultdict(list)
    for rec in scored:
        groups[(rec["model"], rec["pair_type"], "all")].append(rec)
        if rec["pair_type"] == "rule_exception":
            groups[(rec["model"], rec["pair_type"], rec["narrowing"])].append(rec)
            groups[(rec["model"], rec["pair_type"], f"domain={rec['domain']}")].append(rec)

    summary = []
    for (model, ptype, narrowing), recs in sorted(groups.items()):
        n = len(recs)
        k_either = sum(r["flag_either"] for r in recs)
        k_both = sum(r["flag_both"] for r in recs)
        lo, hi = clopper_pearson(k_either, n)
        summary.append({
            "model": model,
            "pair_type": ptype,
            "narrowing": narrowing,
            "n": n,
            "flag_either": k_either,
            "flag_either_rate": round(k_either / n, 3),
            "flag_either_ci95_lo": round(lo, 3),
            "flag_either_ci95_hi": round(hi, 3),
            "flag_both": k_both,
            "mean_max_p_con": round(sum(r["max_p_con"] for r in recs) / n, 3),
        })
    return summary


def write_csv(path, records):
    if not records:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)


def print_report(summary, scored):
    print()
    width = max(len(s["model"]) for s in summary) + 1
    print(f"{'model':<{width}} {'pair_type':<24} {'group':<24} {'n':>3} "
          f"{'flagged':>8} {'rate':>6} {'95% CI':>14} {'both':>5}")
    for s in summary:
        ci = f"[{s['flag_either_ci95_lo']:.2f}, {s['flag_either_ci95_hi']:.2f}]"
        print(f"{s['model']:<{width}} {s['pair_type']:<24} {s['narrowing']:<24} {s['n']:>3} "
              f"{s['flag_either']:>8} {s['flag_either_rate']:>6.2f} {ci:>14} {s['flag_both']:>5}")

    bad = [r for r in scored
           if (r["pair_type"] == "entailment_sanity" and r["flag_either"])
           or (r["pair_type"] == "neutral_sanity" and r["flag_either"])]
    if bad:
        print("\nSanity rows flagged as contradiction (inspect these first):")
        for r in bad:
            print(f"  {r['model']}  {r['pair_id']}  ab={r['ab_label']}  ba={r['ba_label']}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="CSV of pairs (see premise_pairs.csv)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--threshold", type=float, default=None,
                    help="flag when p(contradiction) >= threshold instead of argmax")
    ap.add_argument("--dry-run", action="store_true", help="fake model, no downloads")
    args = ap.parse_args()

    rows = load_pairs(args.pairs)
    os.makedirs(args.out, exist_ok=True)
    print(f"Loaded {len(rows)} pairs from {args.pairs}")

    all_scored, model_info = [], []
    for name in args.models:
        print(f"Scoring with {name} ...")
        clf = StubClassifier(name) if args.dry_run else HFClassifier(name, args.device, args.max_length)
        all_scored.extend(score(rows, clf, args.batch_size, args.threshold))
        model_info.append({"name": clf.name, "revision": clf.revision, "device": clf.device})

    summary = summarize(all_scored)
    write_csv(os.path.join(args.out, "pairs_scored.csv"), all_scored)
    write_csv(os.path.join(args.out, "summary.csv"), summary)

    versions = {"python": platform.python_version()}
    if not args.dry_run:
        import torch
        import transformers
        versions.update(torch=torch.__version__, transformers=transformers.__version__)
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pairs_file": os.path.abspath(args.pairs),
            "pairs_sha256": sha256_file(args.pairs),
            "n_pairs": len(rows),
            "flag_rule": "argmax" if args.threshold is None else f"p_con>={args.threshold}",
            "models": model_info,
            "versions": versions,
            "dry_run": args.dry_run,
        }, f, indent=2)

    print_report(summary, all_scored)
    print(f"\nWrote pairs_scored.csv, summary.csv, run_info.json to {args.out}")


if __name__ == "__main__":
    main()
