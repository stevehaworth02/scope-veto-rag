#!/usr/bin/env python
"""Mechanical candidate-pair enumeration for annotation (pre-registration 3.1).

    python scripts/enumerate_candidates.py --k 20

Rules (every pair is unordered; duplicates by chunk id or by text are dropped):
  R0 all_org        every pair of current sentence chunks within one organization (all Walmart
                    pages together, all Bob's pages together; each UHC policy on its own).
                    Since annotation is local and free, this replaces the earlier rules 1-4
                    (heading path, document k-NN, section, organization k-NN); those are kept
                    in the code behind --legacy-rules only so the earlier counts stay reproducible.
  R5 archived       each archived chunk paired with a current chunk of the same page that
                    shares its heading path or is among the archived chunk's k nearest
                    current neighbours. Beforehand: an archived chunk is dropped only when
                    its full chunk text (heading path included) equals a current chunk of
                    the same page after whitespace normalization; identical archived text
                    across years is collapsed into one chunk that records every year.

Outputs
    eval/keys/candidates.csv        item_id, domain, candidate_kind, rules, doc_a, doc_b, chunk_a,
                                    chunk_b, text_a, text_b, snapshot_years_a (metadata only)
    eval/keys/candidates_items.csv  item_id, domain, item_type, text_a, text_b (annotator input)
    eval/keys/candidates_meta.json  model, k, per-rule and overall counts, pilot recall, misses
                                    with neighbour ranks
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "data", "corpus")
OUT_DIR = os.path.join(ROOT, "eval", "keys")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ORG = {"walmart_return_policy": "walmart", "bobs_help_returns": "bobs", "bobs_help_warranty": "bobs",
       "bobs_help_faq": "bobs", "bobs_standard_warranty": "bobs", "bobs_terms_of_sale": "bobs"}
DOMAIN = {"walmart": "retail", "bobs": "retail"}
RULES = ("all_org", "heading_path", "knn_document", "section", "knn_org", "archived")


def norm(s):
    return " ".join(s.split())


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def section_keys(cs):
    """chunk id -> top-level section key; also returns the depth used (0 = one section)."""
    paths = {c["id"]: tuple(c["heading_path"]) for c in cs}
    maxd = max((len(p) for p in paths.values()), default=0)
    for d in range(1, maxd + 1):
        if len({p[:d] for p in paths.values()}) >= 2:
            return {cid: p[:d] for cid, p in paths.items()}, d
    return {cid: () for cid in paths}, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261023, help="seed for shuffling item ids")
    ap.add_argument("--no-archive", action="store_true")
    ap.add_argument("--legacy-rules", action="store_true",
                    help="use the earlier rules 1-4 instead of all pairs within an organization")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)

    def embed(texts):
        return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    chunks = load_jsonl(os.path.join(CORPUS, "chunks.jsonl"))
    arch_raw = [] if args.no_archive else load_jsonl(os.path.join(CORPUS, "archive_chunks.jsonl"))
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["doc"]].append(c)
    emb = {}                      # chunk id -> embedding (computed once per chunk)
    for doc, cs in by_doc.items():
        for c, e in zip(cs, embed([c["chunk_text"] for c in cs])):
            emb[c["id"]] = e

    pairs = {}                    # (id_a, id_b) sorted -> record
    seen_texts = set()
    rule_counts = {r: 0 for r in RULES}          # pairs produced by each rule (before cross-rule dedup)
    dropped = {"identical_pair_text": 0, "self_or_same_text": 0}

    def add(a, b, rule):
        rule_counts[rule] += 1
        key = tuple(sorted((a["id"], b["id"])))
        if key in pairs:
            pairs[key]["rules"].add(rule)
            return
        if a["id"] == b["id"] or a["chunk_text"] == b["chunk_text"]:
            dropped["self_or_same_text"] += 1
            return
        tkey = tuple(sorted((a["chunk_text"], b["chunk_text"])))
        if tkey in seen_texts:
            dropped["identical_pair_text"] += 1
            return
        seen_texts.add(tkey)
        cur = b if a.get("archived") else a
        pairs[key] = {"chunk_a": a["id"], "chunk_b": b["id"], "text_a": a["chunk_text"], "text_b": b["chunk_text"],
                      "doc_a": a["doc"], "doc_b": b["doc"],
                      "candidate_kind": "archived_vs_current" if a.get("archived") else "within_organization",
                      "domain": DOMAIN.get(ORG.get(cur["doc"], ""), ""),
                      "snapshot_years_a": ",".join(str(y) for y in a.get("snapshot_years", [])),
                      "rules": {rule}}

    def knn_pairs(items, k, rule, targets=None):
        """items: chunks; neighbours among `targets` (default: items). Pairs (item, neighbour)."""
        tg = targets if targets is not None else items
        EI = np.stack([emb[c["id"]] for c in items])
        ET = np.stack([emb[c["id"]] for c in tg])
        sims = EI @ ET.T
        if targets is None:
            np.fill_diagonal(sims, -1)
        kk = min(k, ET.shape[0] - (0 if targets is not None else 1))
        for i, c in enumerate(items):
            for j in np.argsort(-sims[i])[:kk]:
                add(c, tg[int(j)], rule)

    section_depth = {}
    by_org = defaultdict(list)
    for doc, cs in by_doc.items():
        by_org[ORG.get(doc, doc)].extend(cs)
    if args.legacy_rules:
        for doc, cs in by_doc.items():
            groups = defaultdict(list)
            for c in cs:
                groups[tuple(c["heading_path"])].append(c)
            for g in groups.values():
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        add(g[i], g[j], "heading_path")
            knn_pairs(cs, args.k, "knn_document")
            keys, d = section_keys(cs)
            section_depth[doc] = d
            secs = defaultdict(list)
            for c in cs:
                secs[keys[c["id"]]].append(c)
            for g in secs.values():
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        add(g[i], g[j], "section")
        for org, cs in by_org.items():
            knn_pairs(cs, args.k, "knn_org")
    else:
        # R0: every pair of current chunks within an organization
        for org, cs in by_org.items():
            cs = sorted(cs, key=lambda c: c["id"])
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    add(cs[i], cs[j], "all_org")

    # R5 archived vs current
    arch_info = {"raw_chunks": len(arch_raw), "dropped_identical_to_current": 0, "collapsed_across_years": 0,
                 "unique_archived_chunks": 0}
    arch_by_base = defaultdict(dict)       # base doc -> normalized text -> collapsed chunk
    for c in sorted(arch_raw, key=lambda a: (a.get("snapshot_year", 0), a["id"])):
        base = c["doc"].split("@")[0]
        t = norm(c["chunk_text"])
        if t in arch_by_base[base]:
            arch_by_base[base][t]["snapshot_years"].append(c["snapshot_year"])
            arch_info["collapsed_across_years"] += 1
        else:
            rec = dict(c)
            rec["chunk_text"] = t
            rec["snapshot_years"] = [c["snapshot_year"]]
            arch_by_base[base][t] = rec
    for base, recs in arch_by_base.items():
        cs = by_doc.get(base, [])
        if not cs:
            continue
        current_texts = {norm(c["chunk_text"]) for c in cs}
        acs = []
        for t, a in recs.items():
            if t in current_texts:
                arch_info["dropped_identical_to_current"] += 1
            else:
                acs.append(a)
        arch_info["unique_archived_chunks"] += len(acs)
        if not acs:
            continue
        for a, e in zip(acs, embed([a["chunk_text"] for a in acs])):
            emb[a["id"]] = e
        by_path = defaultdict(list)
        for c in cs:
            by_path[tuple(c["heading_path"])].append(c)
        for a in acs:
            for c in by_path.get(tuple(a["heading_path"]), []):
                add(a, c, "archived")
        knn_pairs(acs, args.k, "archived", targets=cs)

    # ---- pilot recall with neighbour ranks for misses
    recall = None
    stats_path = os.path.join(CORPUS, "stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, encoding="utf-8") as f:
            per_pair = json.load(f)["pilot_pairs"]["per_pair"]
        prov_chunks = defaultdict(list)
        for c in chunks:
            prov_chunks[c["provision_id"]].append(c)
        located = [x for x in per_pair if x["status"] == "located" and not x["a_provisions"][0].startswith("uhc_")]
        hit, miss = [], []
        for x in located:
            a_ids = [c["id"] for p in x["a_provisions"] for c in prov_chunks.get(p, [])]
            b_ids = [c["id"] for p in x["b_provisions"] for c in prov_chunks.get(p, [])]
            ok = any(tuple(sorted((a, b))) in pairs for a in a_ids for b in b_ids)
            if ok:
                hit.append(x["pair_id"])
            else:
                # neighbour ranks within the organization for the first chunk of each side
                a, b = a_ids[0], b_ids[0]
                org = ORG.get(a.split(":")[0], "")
                cs = by_org[org]
                E = np.stack([emb[c["id"]] for c in cs])
                ids = [c["id"] for c in cs]
                ia, ib = ids.index(a), ids.index(b)
                ra = int(np.where(np.argsort(-(E @ E[ia])) == ib)[0][0])
                rb = int(np.where(np.argsort(-(E @ E[ib])) == ia)[0][0])
                miss.append({"pair_id": x["pair_id"], "doc_a": a.split(":")[0], "doc_b": b.split(":")[0],
                             "rank_of_b_among_a_neighbours": ra, "rank_of_a_among_b_neighbours": rb,
                             "cosine": float(emb[a] @ emb[b])})
        recall = {"located_in_domain_pairs": len(located), "covered": len(hit), "covered_pairs": hit, "missed": miss}
        print(f"Pilot recall: {len(hit)}/{len(located)} located in-domain pairs covered")
        for m in miss:
            print(f"  missed {m['pair_id']}: {m['doc_a']} vs {m['doc_b']}; rank of B among A's org-wide neighbours "
                  f"{m['rank_of_b_among_a_neighbours']}, of A among B's {m['rank_of_a_among_b_neighbours']}, cos {m['cosine']:.3f}")

    # ---- write
    os.makedirs(OUT_DIR, exist_ok=True)
    recs = list(pairs.values())
    recs.sort(key=lambda r: (r["chunk_a"], r["chunk_b"]))
    random.Random(args.seed).shuffle(recs)
    for n, r in enumerate(recs, 1):
        r["item_id"] = f"cand-{n:05d}"
        r["item_type"] = r["candidate_kind"]
        r["rules"] = "+".join(sorted(r["rules"]))
    cols = ["item_id", "domain", "candidate_kind", "rules", "doc_a", "doc_b", "chunk_a", "chunk_b", "text_a", "text_b", "snapshot_years_a"]
    with open(os.path.join(OUT_DIR, "candidates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, quoting=csv.QUOTE_ALL, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    with open(os.path.join(OUT_DIR, "candidates_items.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "domain", "item_type", "text_a", "text_b"], quoting=csv.QUOTE_ALL, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    unique_by_rule = {r: sum(1 for x in recs if r in x["rules"].split("+")) for r in RULES}
    only_by_rule = {r: sum(1 for x in recs if x["rules"] == r) for r in RULES}
    n_arch = sum(1 for r in recs if r["candidate_kind"] == "archived_vs_current")
    meta = {"embed_model": EMBED_MODEL, "k": args.k, "seed": args.seed, "n_candidates": len(recs),
            "n_within_organization": len(recs) - n_arch, "n_archived_vs_current": n_arch,
            "pairs_generated_per_rule_before_dedup": rule_counts,
            "unique_candidates_containing_rule": unique_by_rule, "unique_candidates_only_from_rule": only_by_rule,
            "dropped": dropped, "archived": arch_info, "section_depth_per_document": section_depth,
            "pilot_recall": recall, "per_doc_a": {d: sum(1 for r in recs if r["doc_a"] == d) for d in sorted({r["doc_a"] for r in recs})}}
    with open(os.path.join(OUT_DIR, "candidates_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"\ncandidates: {len(recs)} unique ({len(recs) - n_arch} within-organization, {n_arch} archived-vs-current)")
    print("generated per rule (before dedup):", rule_counts)
    print("unique candidates that include each rule:", unique_by_rule)
    print("unique candidates from that rule alone:", only_by_rule)
    print("archived:", arch_info)
    print("section depth per document:", section_depth)
    print(f"wrote eval/keys/candidates.csv, candidates_items.csv, candidates_meta.json (model {EMBED_MODEL}, k={args.k})")


if __name__ == "__main__":
    main()
