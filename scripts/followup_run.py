#!/usr/bin/env python
"""Follow-up (Dec 4): run delete rules on a follow-up question set (PREREGISTRATION.md, "Follow-up (Dec 4)").

    python scripts/followup_run.py --set dev [--rules C0,C1,C3,SPEC,CONF,NEW,C3+NEW]

Separate from the registered run: reads the frozen components through scripts/run_pipeline.py (retriever,
NLI model and cache, revision 1 extraction prompt, vocabulary and cache, generator, answer prompt, Ollama
settings, automatic scoring) and writes only to data/results/pipeline/followup_<set>/.

Items       eval/keys/followup_<set>_items.csv, with the blind key check applied
            (<blind folder or results folder>/batch_<set>_questions_check.csv):
            kept if key_correct = yes; key replaced by corrected_answer if no; dropped if unanswerable.
Corpus      all current chunks, plus the older or rewritten passage of each outdated pair, with its date.
Rules       all use C1's flags (contradiction argmax in either order; pairs visited in rank order, only while
            both passages are present) and the revision 1 condition sets (no is-a table):
  C0      no filter
  C1      drop the lower-ranked passage
  C3      delete (lower-ranked) only when the two condition sets are identical; failed extraction: as C1
  SPEC    one set strictly contains the other: drop the broader passage (smaller set); otherwise as C1
  CONF    as C1, only for pairs with contradiction probability >= 0.9 in an order where it is the argmax
  NEW     different dates: drop the older; otherwise keep both
  C3+NEW  identical sets: drop the older (the lower-ranked if dates are equal); otherwise keep; failed extraction: as C1
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
import run_pipeline as rp  # noqa: E402

BLIND = os.path.join(os.path.expanduser("~"), "Desktop", "blind_validation")
ALL_RULES = ["C0", "C1", "C3", "SPEC", "CONF", "NEW", "C3+NEW"]
TYPES = ["exception", "rule-only", "outdated"]
CONF_MIN = 0.9
CURRENT_DATE = "2026-10-23"


def load_items(name, out_dir):
    rows = rp.read_csv(os.path.join(rp.KEYS_DIR, f"followup_{name}_items.csv"))
    local = os.path.join(out_dir, f"batch_{name}_questions_check.csv")
    if not os.path.exists(local):
        shutil.copyfile(os.path.join(BLIND, f"batch_{name}_questions_check.csv"), local)
    check_rows = rp.read_csv(local)
    idcol = "q_id" if "q_id" in check_rows[0] else "pair_id"
    check = {r[idcol].strip(): r for r in check_rows}
    if len(check) != len(check_rows) or set(check) != {r["blind_id"] for r in rows}:
        sys.exit("the key-check file does not hold exactly the questions sent")
    kept, tally = [], Counter()
    for r in rows:
        c = check[r["blind_id"]]
        verdict = c["key_correct"].strip().lower()
        tally[(r["type"], verdict)] += 1
        if verdict == "unanswerable":
            continue
        if verdict == "no":
            new = c["corrected_answer"].strip()
            if not new:
                sys.exit("a key judged wrong has no corrected answer")
            r = dict(r, answer_key=new, key_source="key checker")
        elif verdict != "yes":
            sys.exit(f"unknown key-check verdict: {verdict}")
        else:
            r = dict(r, key_source=r["source"])
        kept.append(r)
    rp.write_csv(os.path.join(out_dir, "items_final.csv"), kept,
                 ["item_id", "type", "source", "key_source", "pair", "org", "answer_side", "date_a", "date_b", "question", "answer_key"])
    return kept, {f"{t} | {v}": n for (t, v), n in sorted(tally.items())}


def build_corpus(items):
    corpus, index = [], {}
    with open(os.path.join(rp.ROOT, "data", "corpus", "chunks.jsonl"), encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            t = rp.norm(c["chunk_text"])
            if t not in index:
                index[t] = len(corpus)
                corpus.append({"id": c["id"], "text": c["chunk_text"], "source": "current", "date": CURRENT_DATE})
    n_current = len(corpus)
    for it in items:
        if it["type"] != "outdated":
            continue
        for t, d in ((it["text_a"], it["date_a"]), (it["text_b"], it["date_b"])):
            if rp.norm(t) not in index:
                if d == CURRENT_DATE:
                    sys.exit("a passage dated as current is not a current chunk")
                index[rp.norm(t)] = len(corpus)
                corpus.append({"id": "old:" + rp.sha(rp.norm(t))[:12], "text": t, "source": "older or rewritten", "date": d})
    return corpus, index, n_current


def retrieve(items, corpus, out_dir):
    path = os.path.join(out_dir, "retrieval.json")
    corpus_sha = rp.sha(*[c["id"] + "|" + c["text"] for c in corpus])
    q_sha = rp.sha(*sorted(f"{it['item_id']}|{it['question']}" for it in items))
    if os.path.exists(path):
        saved = json.load(open(path, encoding="utf-8"))
        if saved["corpus_sha256"] == corpus_sha and saved["questions_sha256"] == q_sha:
            return saved["ranked"], True
        sys.exit("retrieval.json was made for a different corpus or question set")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(rp.EMBED_MODEL)
    emb = model.encode([c["text"] for c in corpus], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q = model.encode([it["question"] for it in items], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    sims = q @ emb.T
    ranked = {it["item_id"]: sorted(range(len(corpus)), key=lambda j: (-float(sims[row][j]), j))[:rp.TOP_K]
              for row, it in enumerate(items)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model": rp.EMBED_MODEL, "k": rp.TOP_K, "corpus_sha256": corpus_sha, "questions_sha256": q_sha, "ranked": ranked}, f)
    del model, emb, q, sims
    rp.free_torch()
    return ranked, False


def run_rule(rule, texts, flags, pcon, conds, date):
    """Returns the kept mask and the visits (i, j, action); action is keep, drop_i or drop_j (i ranked above j)."""
    present, visits = [True] * len(texts), []
    if rule == "C0":
        return present, visits
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if not (present[i] and present[j]):
                continue
            x, y = texts[i], texts[j]
            if not flags[frozenset((x, y))]:
                continue
            cx, cy = conds[x], conds[y]
            failed = cx is None or cy is None
            older = None if date[x] == date[y] else ("drop_i" if date[x] < date[y] else "drop_j")
            if rule == "C1":
                act = "drop_j"
            elif rule == "C3":
                act = "drop_j" if failed or cx == cy else "keep"
            elif rule == "SPEC":
                act = "drop_j" if failed else ("drop_i" if cx < cy else "drop_j" if cy < cx else "drop_j")
            elif rule == "CONF":
                act = "drop_j" if pcon[frozenset((x, y))] >= CONF_MIN else "keep"
            elif rule == "NEW":
                act = older or "keep"
            elif rule == "C3+NEW":
                act = "drop_j" if failed else ((older or "drop_j") if cx == cy else "keep")
            else:
                sys.exit(f"unknown rule {rule}")
            visits.append((i, j, act))
            if act == "drop_j":
                present[j] = False
            elif act == "drop_i":
                present[i] = False
    return present, visits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "test"])
    ap.add_argument("--rules", default=",".join(ALL_RULES))
    ap.add_argument("--eligible", default="C1,C3,SPEC,CONF,NEW,C3+NEW")
    args = ap.parse_args()
    rules = args.rules.split(",")
    out_dir = os.path.join(rp.ROOT, "data", "results", "pipeline", f"followup_{args.set}")
    os.makedirs(out_dir, exist_ok=True)

    items, check_tally = load_items(args.set, out_dir)
    corpus, index, n_current = build_corpus(items)
    with open(os.path.join(out_dir, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for c in corpus:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    ranked, reused = retrieve(items, corpus, out_dir)
    ctx = {it["item_id"]: [corpus[j]["text"] for j in ranked[it["item_id"]]] for it in items}
    date = {c["text"]: c["date"] for c in corpus}
    print(f"items: {dict(Counter(it['type'] for it in items))}; corpus {n_current} current + {len(corpus) - n_current} older or rewritten; "
          f"retrieval {'reused' if reused else 'computed'}", flush=True)

    # ---- C1 flags (frozen NLI model; cached where the pair was scored before)
    pairs = set()
    for tx in ctx.values():
        for i in range(len(tx)):
            for j in range(i + 1, len(tx)):
                pairs.add(tuple(sorted((tx[i], tx[j]))))
    flags, n_nli, _ = rp.nli_flags(pairs, rp.NLI_PRIMARY)
    nli = rp.JsonlCache("nli_" + rp.re.sub(r"[^A-Za-z0-9]+", "_", rp.NLI_PRIMARY) + ".jsonl")
    pcon = {}
    for x, y in pairs:
        recs = [nli.get(rp.sha(rp.NLI_PRIMARY, p, h)) for p, h in ((x, y), (y, x))]
        pcon[frozenset((x, y))] = max([r["p_con"] for r in recs if r["argmax"] == "contradiction"], default=0.0)
    rp.free_torch()
    print(f"C1: {len(pairs)} passage pairs, {n_nli} new NLI calls, {sum(flags.values())} flagged", flush=True)

    # ---- revision 1 extractions (frozen prompt and vocabulary; cached where the passage was extracted before)
    ex = rp.load_extractor()
    need = {t for tx in ctx.values() for t in tx}
    conds, n_ext = rp.extract_conditions(need, ex, 1)
    print(f"extraction: {len(need)} passages, {n_ext} new, {sum(v is None for v in conds.values())} failed", flush=True)

    # ---- filters
    kept, visits = {}, {}
    for r in rules:
        for it in items:
            kept[(r, it["item_id"])], visits[(r, it["item_id"])] = run_rule(r, ctx[it["item_id"]], flags, pcon, conds, date)

    def answer_text(it):
        return it["text_a"] if it["answer_side"] == "A" else it["text_b"]

    def other_text(it):
        return it["text_b"] if it["answer_side"] == "A" else it["text_a"]

    def rank_of(it, t):
        texts = [rp.norm(x) for x in ctx[it["item_id"]]]
        return texts.index(rp.norm(t)) if rp.norm(t) in texts else None

    # ---- generation (frozen generator and prompt; cached where the same question and context were answered before)
    contexts = {(r, it["item_id"]): tuple(x for x, k in zip(ctx[it["item_id"]], kept[(r, it["item_id"])]) if k)
                for r in rules for it in items}
    q_of = {it["item_id"]: it["question"] for it in items}
    jobs = {(q_of[i], c) for (r, i), c in contexts.items()}
    answers, n_gen, _ = rp.generate_answers(jobs, 1)
    print(f"generation: {len(jobs)} distinct (question, context) jobs, {n_gen} new", flush=True)

    # ---- scoring
    grades = {}
    gpath = os.path.join(out_dir, f"grading_batch_{args.set}_followup_grades.csv")
    if os.path.exists(gpath):
        grades = {r["grade_id"].strip(): r["grade"].strip().lower() for r in rp.read_csv(gpath)}
    arows, undecided, score = [], {}, defaultdict(dict)
    for it in items:
        for r in rules:
            ans = answers[(it["question"], contexts[(r, it["item_id"])])]
            if ans is None:
                sys.exit("an answer could not be generated; stopping")
            auto = rp.auto_score(ans, it["answer_key"])
            gid = "g-" + rp.sha(it["question"], it["answer_key"], rp.final_line(ans) or "")[:12]
            if auto == "undecided" and gid not in grades:
                undecided[gid] = {"grade_id": gid, "question": it["question"], "answer_key": it["answer_key"], "answer": rp.final_line(ans)}
            final = auto if auto != "undecided" else grades.get(gid, "undecided")
            score[it["item_id"]][r] = final
            ar, orr = rank_of(it, answer_text(it)), rank_of(it, other_text(it))
            arows.append({"item_id": it["item_id"], "type": it["type"], "rule": r,
                          "passages_kept": sum(kept[(r, it["item_id"])]),
                          "answer_passage_rank": "" if ar is None else ar + 1,
                          "answer_passage_kept": "" if ar is None else int(kept[(r, it["item_id"])][ar]),
                          "other_passage_rank": "" if orr is None else orr + 1,
                          "other_passage_kept": "" if orr is None else int(kept[(r, it["item_id"])][orr]),
                          "final_line": rp.final_line(ans) or "", "auto": auto, "grade_id": gid if auto == "undecided" else "",
                          "score": final, "answer": ans})
    rp.write_csv(os.path.join(out_dir, "answers.csv"), arows, list(arows[0].keys()))
    batch = sorted(undecided.values(), key=lambda r: r["grade_id"])
    random.Random(f"grading_followup_{args.set}:{rp.SEED}").shuffle(batch)
    rp.write_csv(os.path.join(out_dir, f"grading_batch_{args.set}_followup.csv"), batch, ["grade_id", "question", "answer_key", "answer"])

    # ---- report
    eligible = [r for r in args.eligible.split(",") if r in rules]
    report = {"label": "Follow-up (Dec 4): after the registered test run; not part of the registered analysis",
              "set": args.set, "rules": rules, "eligible_to_win": eligible, "key_check": check_tally,
              "items": dict(Counter(it["type"] for it in items)),
              "corpus": {"current": n_current, "older_or_rewritten": len(corpus) - n_current},
              "new_calls": {"nli": n_nli, "extractions": n_ext, "generations": n_gen},
              "extractions_failed": sum(v is None for v in conds.values()),
              "flagged_pairs": int(sum(flags.values())), "flagged_pairs_conf_0.9": sum(1 for k, v in flags.items() if v and pcon[k] >= CONF_MIN),
              "grading": {"undecided_rows_to_grade": len(batch), "grades_available": len(grades),
                          "answers_still_undecided": sum(1 for a in arows if a["score"] == "undecided")},
              "by_rule": {}}
    for r in rules:
        blk = {"passages_deleted": sum(len(ctx[it["item_id"]]) - sum(kept[(r, it["item_id"])]) for it in items),
               "flagged_pairs_visited": sum(len(visits[(r, it["item_id"])]) for it in items),
               "accuracy": {}, "answer_passage_kept": {}}
        accs = []
        for t in TYPES:
            sub = [it for it in items if it["type"] == t]
            k = sum(score[it["item_id"]][r] == "correct" for it in sub)
            blk["accuracy"][t] = dict(rp.rate(k, len(sub)), undecided=sum(score[it["item_id"]][r] == "undecided" for it in sub))
            accs.append(k / len(sub) if sub else 0.0)
            got = [it for it in sub if rank_of(it, answer_text(it)) is not None]
            blk["answer_passage_kept"][t] = rp.rate(sum(bool(kept[(r, it["item_id"])][rank_of(it, answer_text(it))]) for it in got), len(got))
        blk["average_accuracy_over_types"] = round(sum(accs) / len(accs), 4)
        report["by_rule"][r] = blk
    if report["grading"]["answers_still_undecided"] == 0 and eligible:
        best = sorted(eligible, key=lambda r: (-report["by_rule"][r]["average_accuracy_over_types"], report["by_rule"][r]["passages_deleted"]))
        report["selection"] = {"rule": "highest average accuracy over the three types, equal weight; ties to the rule that deletes less",
                               "order": [(r, report["by_rule"][r]["average_accuracy_over_types"], report["by_rule"][r]["passages_deleted"]) for r in best],
                               "winner": best[0]}
    else:
        report["selection"] = "not made: answers are still undecided"
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("items", "key_check", "corpus", "new_calls", "extractions_failed", "flagged_pairs",
                                             "flagged_pairs_conf_0.9", "grading")}, indent=1))
    print(f"wrote {os.path.relpath(out_dir, rp.ROOT)}")


if __name__ == "__main__":
    main()
