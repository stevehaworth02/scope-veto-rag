#!/usr/bin/env python
"""Draw the seeded validation sample (pre-registration 3.4).

Default: the stratified 165-pair design (amendment of Dec 4, 2026)

    python scripts/sample_validation.py --seed 20261023

Sampling frame: test-split pairs whose FIRST pass-1 annotation attempt returned
a valid label. A pair whose first attempt failed is excluded even if a later
retry returned a label (the first attempt is final). Strata are the annotator's
(Qwen's) labels:

    60  Exception      within-organization pairs only (archived-vs-current
                       pairs are contradiction candidates, 3.1 / 3.3)
    30  Contradiction  all test pairs
    15  Restatement    all test pairs
    30  No conflict    from the top similarity decile of the No-conflict pairs
    30  No conflict    at random from the remaining No-conflict pairs

Similarity is the cosine of the two chunk texts' all-MiniLM-L6-v2 embeddings
(the model that built the candidate list). The top decile is the first
ceil(n / 10) No-conflict pairs by similarity, ties broken by item id. Each
stratum is drawn with random.Random(seed).sample from the stratum sorted by
item id, in the order listed above, and the 165 are then shuffled.

The draw is made once: the script refuses to run when the sample key exists.

Writes
    eval/validation_items.csv               item_id, text_a, text_b (shuffled). This is the only
                                            file the reference labeler and the sheet builders read.
    eval/keys/validation_sample.csv         item_id, organization, candidate_kind, stratum,
                                            substratum, similarity. Never shown to a labeler.
    eval/keys/validation_sample_meta.json   seed, frame sizes, counts, decile cut-off, input hashes

--legacy keeps the earlier design (a fraction of every domain x AI-label
stratum plus No-conflict extras) with its original options and outputs:

    python scripts/sample_validation.py --legacy --items eval/keys/candidates_items.csv \
        --labels eval/cache/ai_labels_candidates.csv --seed 20261023 \
        --fraction 0.25 --no-conflict-extra 30 --dev-subset 15

    eval/validation_blind.csv, eval/validation_questions_blind.csv, eval/dev_part1_blind.csv,
    eval/keys/validation_sample.csv, eval/keys/validation_sample_seed.txt
Item ids must not encode the item type.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import BLIND_COLUMNS, read_csv, read_labels, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DESIGN = [  # (stratum = annotator label, substratum, n)
    ("Exception", "within_organization", 60),
    ("Contradiction", "all", 30),
    ("Restatement", "all", 15),
    ("No conflict", "top_similarity_decile", 30),
    ("No conflict", "random", 30),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def first_attempt_failures(cache_path, item_ids):
    """Item ids whose first pass-1 record in the annotation cache is an error."""
    first = {}
    with open(cache_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            i = rec["item_id"]
            if rec.get("pass", 1) == 1 and i in item_ids and i not in first:
                first[i] = bool(rec.get("error"))
    missing = item_ids - set(first)
    if missing:
        sys.exit(f"{len(missing)} test items have no pass-1 record in {cache_path}")
    return {i for i, failed in first.items() if failed}


def similarities(rows):
    """Cosine similarity of text_a and text_b for each row, as {item_id: float}."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    texts = sorted({r["text_a"] for r in rows} | {r["text_b"] for r in rows})
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    index = {t: n for n, t in enumerate(texts)}
    return {r["item_id"]: float(emb[index[r["text_a"]]] @ emb[index[r["text_b"]]]) for r in rows}


def stratified(args):
    key_path = os.path.join(args.out_dir, "keys", "validation_sample.csv")
    if os.path.exists(key_path):
        sys.exit(f"{os.path.relpath(key_path, ROOT)} exists: the validation sample is drawn once and is not redrawn")

    split = {r["item_id"]: r for r in read_csv(args.split)}
    items = [r for r in read_csv(args.items) if split.get(r["item_id"], {}).get("split") == "test"]
    if not items:
        sys.exit("no test-split items in the items file")
    ids = {r["item_id"] for r in items}
    failed = first_attempt_failures(args.cache, ids)
    labels = read_labels(args.labels)

    frame = defaultdict(list)
    for r in sorted(items, key=lambda r: r["item_id"]):
        i = r["item_id"]
        if i in failed or i not in labels:
            continue
        r["organization"], r["candidate_kind"] = split[i]["stratum"].split("/")
        r["stratum"] = labels[i][0]
        frame[r["stratum"]].append(r)
    n_frame = sum(len(v) for v in frame.values())
    print(f"test items {len(items)}; first-attempt failures excluded {len(failed)}; sampling frame {n_frame}")

    no_conflict = frame["No conflict"]
    sim = similarities(no_conflict)
    ranked = sorted(no_conflict, key=lambda r: (-sim[r["item_id"]], r["item_id"]))
    top = ranked[:math.ceil(len(ranked) / 10)]
    cutoff = sim[top[-1]["item_id"]]

    rng = random.Random(args.seed)
    sample, pools = [], {}
    for stratum, sub, n in DESIGN:
        if sub == "within_organization":
            pool = [r for r in frame[stratum] if r["candidate_kind"] == "within_organization"]
        elif sub == "top_similarity_decile":
            pool = sorted(top, key=lambda r: r["item_id"])
        elif sub == "random":
            drawn = {r["item_id"] for r in sample}
            pool = [r for r in frame[stratum] if r["item_id"] not in drawn]
        else:
            pool = frame[stratum]
        if len(pool) < n:
            sys.exit(f"stratum {stratum}/{sub}: only {len(pool)} pairs, {n} needed")
        pools[f"{stratum}/{sub}"] = len(pool)
        for r in rng.sample(pool, n):
            r["substratum"] = sub
            r["similarity"] = f"{sim[r['item_id']]:.4f}" if r["item_id"] in sim else ""
            sample.append(r)
        print(f"  {stratum:<14} {sub:<22} {n}/{len(pool)}")
    if len({r["item_id"] for r in sample}) != len(sample):
        sys.exit("duplicate item in the sample")
    rng.shuffle(sample)

    os.makedirs(os.path.join(args.out_dir, "keys"), exist_ok=True)
    items_path = os.path.join(args.out_dir, "validation_items.csv")
    write_csv(items_path, sample, ["item_id", "text_a", "text_b"])
    write_csv(key_path, sample, ["item_id", "organization", "candidate_kind", "stratum", "substratum", "similarity"])
    meta = {
        "design": "stratified, pre-registration 3.4 as amended on Dec 4, 2026",
        "seed": args.seed,
        "drawn_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_sample": len(sample),
        "n_test_items": len(items),
        "n_first_attempt_failures_excluded": len(failed),
        "n_frame": n_frame,
        "frame_by_label": {k: len(v) for k, v in sorted(frame.items())},
        "pool_sizes": pools,
        "drawn": {f"{s}/{sub}": n for s, sub, n in DESIGN},
        "sample_by_organization_and_kind": dict(sorted(Counter(
            f"{r['stratum']} | {r['organization']}/{r['candidate_kind']}" for r in sample).items())),
        "similarity": {"model": EMBED_MODEL, "top_decile_size": len(top), "top_decile_min_cosine": round(cutoff, 4)},
        "inputs_sha256": {os.path.relpath(p, ROOT).replace(os.sep, "/"): sha256_file(p)
                          for p in (args.items, args.labels, args.split, args.cache)},
    }
    with open(os.path.join(args.out_dir, "keys", "validation_sample_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"validation sample: {len(sample)} pairs -> {os.path.relpath(items_path, ROOT)}")
    print(f"key (never shown to a labeler): {os.path.relpath(key_path, ROOT)}")


def legacy(args):
    if not args.items:
        sys.exit("--legacy needs --items")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--legacy", action="store_true", help="the earlier fraction-based design (see above)")
    ap.add_argument("--items", help="items file: item_id, domain, text_a, text_b [, item_type] "
                                    "(default: eval/keys/candidates_items_test.csv)")
    ap.add_argument("--labels", help="AI label file (default: eval/cache/ai_labels_test.csv; "
                                     "with --legacy, optional: item type = AI label)")
    ap.add_argument("--split", default=os.path.join(ROOT, "eval", "keys", "split.csv"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "eval", "cache", "annotations.jsonl"),
                    help="annotation cache, used to find first-attempt failures")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "eval"))
    ap.add_argument("--fraction", type=float, default=0.25, help="--legacy only")
    ap.add_argument("--no-conflict-extra", type=int, default=30, help="--legacy only")
    ap.add_argument("--screener", help="--legacy only: screener output (eval/cache/screen_<tag>.csv); under cost "
                                       "option (b) half of the No-conflict extra items are drawn from screener rejects")
    ap.add_argument("--dev-subset", type=int, default=15, help="--legacy only")
    args = ap.parse_args()
    if args.legacy:
        legacy(args)
        return
    args.items = args.items or os.path.join(ROOT, "eval", "keys", "candidates_items_test.csv")
    args.labels = args.labels or os.path.join(ROOT, "eval", "cache", "ai_labels_test.csv")
    stratified(args)


if __name__ == "__main__":
    main()
