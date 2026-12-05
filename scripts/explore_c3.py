#!/usr/bin/env python
"""EXPLORATORY, after the test results were seen; not part of the registered analysis.

C3, "delete only within the same group": for each C1-flagged pair, visited in rank order as in C1,
compare revision 1's cached condition sets (no is-a table). Identical sets: C1 deletes as usual.
Any other case: keep both. Failed extraction: C1 decides.

    python scripts/explore_c3.py

Reads the registered test run (data/results/pipeline/test_fable: corpus, retrieval, answers, grades)
and the NLI and extraction caches. Makes no retrieval, NLI or extraction call. Generates only the
answers for C3 contexts that are not in the answer cache. Writes only to
data/results/pipeline/test_fable_c3_exploratory/ and, for new undecided answers, the blind batch.
"""
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
import run_pipeline as rp  # noqa: E402

REG = os.path.join(rp.ROOT, "data", "results", "pipeline", "test_fable")
OUT = os.path.join(rp.ROOT, "data", "results", "pipeline", "test_fable_c3_exploratory")
BLIND = os.path.join(os.path.expanduser("~"), "Desktop", "blind_validation")
SIX = None  # filled below: items C0 answers correctly and C1 does not


def main():
    os.makedirs(OUT, exist_ok=True)
    items = rp.load_items("test", "fable")
    exc = [it for it in items if it["type"] == "exception"]
    con = [it for it in items if it["type"] == "contradiction"]
    corpus = [json.loads(line) for line in open(os.path.join(REG, "corpus.jsonl"), encoding="utf-8")]
    ranked = json.load(open(os.path.join(REG, "retrieval.json"), encoding="utf-8"))["ranked"]
    ctx = {it["item_id"]: [corpus[j]["text"] for j in ranked[it["item_id"]]] for it in exc}

    nli = rp.JsonlCache("nli_" + rp.re.sub(r"[^A-Za-z0-9]+", "_", rp.NLI_PRIMARY) + ".jsonl")
    ex = rp.load_extractor()
    ext = rp.JsonlCache("c2_extract.jsonl")

    class Flags(dict):
        def __missing__(self, k):
            x, y = tuple(k) if len(k) == 2 else (next(iter(k)),) * 2
            recs = [nli.get(rp.sha(rp.NLI_PRIMARY, p, h)) for p, h in ((x, y), (y, x))]
            if any(r is None for r in recs):
                sys.exit("an NLI result is not in the cache; nothing is recomputed in this exploratory script")
            self[k] = any(r["argmax"] == "contradiction" for r in recs)
            return self[k]

    flags = Flags()

    def conds(t):
        rec = ext.get(rp.sha(rp.EXTRACT_MODEL, ex["prompt_sha"], ex["vocab_sha"], t))
        if rec is None:
            sys.exit("an extraction is not in the cache; nothing is recomputed in this exploratory script")
        return None if rec["conditions"] is None else frozenset(tuple(c) for c in rec["conditions"])

    def veto_c2(x, y):                      # registered rule, for the comparison columns only
        cx, cy = conds(x), conds(y)
        return cx is not None and cy is not None and (cx < cy or cy < cx)

    def veto_c3(x, y):                      # keep both unless the two condition sets are identical
        cx, cy = conds(x), conds(y)
        return cx is not None and cy is not None and cx != cy

    c1 = {i: rp.run_filter(t, flags, None) for i, t in ctx.items()}
    c2 = {i: rp.run_filter(t, flags, veto_c2) for i, t in ctx.items()}
    c3 = {i: rp.run_filter(t, flags, veto_c3) for i, t in ctx.items()}

    # consistency with the registered run: C1 and C2 kept counts must match filter.csv
    reg_filter = {r["item_id"]: r for r in rp.read_csv(os.path.join(REG, "filter.csv"))}
    for i in ctx:
        if sum(c1[i][0]) != int(reg_filter[i]["kept_C1"]) or sum(c2[i][0]) != int(reg_filter[i]["kept_C2"]):
            sys.exit("the filters rebuilt from the caches do not match the registered run")

    for it in exc:
        texts = [rp.norm(x) for x in ctx[it["item_id"]]]
        it["rule_rank"] = texts.index(rp.norm(it["rule_text"])) if rp.norm(it["rule_text"]) in texts else None
        it["exc_rank"] = texts.index(rp.norm(it["exception_text"])) if rp.norm(it["exception_text"]) in texts else None
    co = [it for it in exc if it["rule_rank"] is not None and it["exc_rank"] is not None]

    def is_syn(it):
        return it["kind"] == "synthetic"

    exc_flagged = [it for it in exc if flags[frozenset((it["rule_text"], it["exception_text"]))]]
    con_flagged = [it for it in con if flags[frozenset((it["text_a"], it["text_b"]))]]
    con_vetoed = [it for it in con_flagged if veto_c3(it["text_a"], it["text_b"])]
    visits = [v for i in ctx for v in c3[i][1]]
    evaluated, vetoed = len(visits) + len(con_flagged), sum(v[2] for v in visits) + len(con_vetoed)
    found_f = [it for it in con_flagged if not is_syn(it)]
    syn_f = [it for it in con_flagged if is_syn(it)]
    report = {
        "label": "EXPLORATORY, after the test results were seen; not part of the registered analysis",
        "rule": "C3: among C1-flagged pairs, delete only when the two condition sets are identical (revision 1 extractions, no is-a table); failed extraction: C1 decides",
        "veto_rate_on_C1_flagged_pairs": rp.rate(vetoed, evaluated),
        "veto_rate_inside_top10_only": rp.rate(sum(v[2] for v in visits), len(visits)),
        "pair_level": {
            "exception_pairs_flagged_by_C1": rp.rate(len(exc_flagged), len(exc)),
            "flagged_exception_pairs_vetoed": rp.rate(sum(veto_c3(it["rule_text"], it["exception_text"]) for it in exc_flagged), len(exc_flagged)),
            "flagged_contradictions_vetoed_found": rp.rate(sum(it in con_vetoed for it in found_f), len(found_f)),
            "flagged_contradictions_vetoed_synthetic": rp.rate(sum(it in con_vetoed for it in syn_f), len(syn_f)),
            "flagged_contradictions_vetoed_together": rp.rate(len(con_vetoed), len(con_flagged))},
        "retention_co_retrieved": {c: rp.rate(sum(bool(f[it["item_id"]][0][it["exc_rank"]]) for it in co), len(co))
                                   for c, f in (("C1", c1), ("C2", c2), ("C3", c3))},
        "passages_kept_mean": {c: round(sum(sum(f[i][0]) for i in ctx) / len(ctx), 2) for c, f in (("C1", c1), ("C2", c2), ("C3", c3))},
    }

    # ---- answers: C0, C1, C2 from the registered run; C3 generated only where not cached
    reg = {}
    for r in rp.read_csv(os.path.join(REG, "answers.csv")):
        reg[(r["item_id"], r["condition"])] = r
    contexts = {it["item_id"]: tuple(x for x, keep in zip(ctx[it["item_id"]], c3[it["item_id"]][0]) if keep) for it in exc}
    jobs = {(it["question"], contexts[it["item_id"]]) for it in exc}
    answers, n_new, _ = rp.generate_answers(jobs, 1)
    report["generation"] = {"c3_jobs": len(jobs), "new_generations": n_new,
                            "c3_context_equal_to_C0": sum(all(c3[i][0]) for i in ctx),
                            "c3_context_equal_to_C1": sum(c3[i][0] == c1[i][0] for i in ctx)}

    grades = {}
    for path in (os.path.join(REG, "grading_batch_grades.csv"), os.path.join(OUT, "grading_batch_c3_grades.csv")):
        if os.path.exists(path):
            grades.update({r["grade_id"].strip(): r["grade"].strip().lower() for r in rp.read_csv(path)})
    rows, new_undecided, reused = [], {}, 0
    score = {}
    for it in exc:
        i = it["item_id"]
        ans = answers[(it["question"], contexts[i])]
        if ans is None:
            sys.exit("a C3 answer could not be generated; stopping")
        auto = rp.auto_score(ans, it["answer_key"])
        gid = "g-" + rp.sha(it["question"], it["answer_key"], rp.final_line(ans) or "")[:12]
        final = auto
        if auto == "undecided":
            if gid in grades:
                final, reused = grades[gid], reused + 1
            else:
                new_undecided[gid] = {"grade_id": gid, "question": it["question"], "answer_key": it["answer_key"],
                                      "answer": rp.final_line(ans)}
        score[i] = {c: reg[(i, c)]["score"] for c in ("C0", "C1", "C2")}
        score[i]["C3"] = final
        rows.append({"item_id": i, "condition": "C3", "final_line": rp.final_line(ans) or "", "auto": auto,
                     "grade_id": gid if auto == "undecided" else "", "score": final, "answer": ans})
    rp.write_csv(os.path.join(OUT, "answers_c3.csv"), rows, list(rows[0].keys()))
    batch = sorted(new_undecided.values(), key=lambda r: r["grade_id"])
    random.Random(f"grading_c3:{rp.SEED}").shuffle(batch)
    rp.write_csv(os.path.join(OUT, "grading_batch_c3.csv"), batch, ["grade_id", "question", "answer_key", "answer"])
    report["scoring"] = {"c3_auto_decided": sum(r["auto"] != "undecided" for r in rows), "grades_reused": reused,
                         "new_undecided_rows": len(batch), "still_undecided": sum(s["C3"] == "undecided" for s in score.values())}

    ids = [it["item_id"] for it in exc]
    acc = {}
    for c in ("C0", "C1", "C2", "C3"):
        dec = [i for i in ids if score[i][c] != "undecided"]
        acc[c] = {"correct": sum(score[i][c] == "correct" for i in ids), "undecided": len(ids) - len(dec),
                  "accuracy_on_decided": rp.rate(sum(score[i][c] == "correct" for i in dec), len(dec))}
    tests = []
    for a, b in (("C3", "C1"), ("C3", "C0")):
        ok = [i for i in ids if score[i][a] != "undecided" and score[i][b] != "undecided"]
        bb = sum(score[i][a] == "correct" and score[i][b] != "correct" for i in ok)
        cc = sum(score[i][a] != "correct" and score[i][b] == "correct" for i in ok)
        tests.append({"comparison": f"{a} vs {b}", "paired_items": len(ok), f"{a}_only_correct": bb, f"{b}_only_correct": cc,
                      "mcnemar_exact_p": round(rp.mcnemar_exact(bb, cc), 4)})
    for t, adj in zip(tests, rp.holm([t["mcnemar_exact_p"] for t in tests])):
        t["holm_p_over_these_two"] = round(adj, 4)
    six = [i for i in ids if score[i]["C0"] == "correct" and score[i]["C1"] != "correct"]
    report["answers"] = {"accuracy": acc, "tests": tests,
                         "C0_correct_C1_wrong_items": {i: score[i]["C3"] for i in six},
                         "C1_correct_C3_not_correct_items": {i: score[i]["C3"] for i in ids if score[i]["C1"] == "correct" and score[i]["C3"] != "correct"},
                         "C0_correct_C3_not_correct_items": {i: score[i]["C3"] for i in ids if score[i]["C0"] == "correct" and score[i]["C3"] != "correct"},
                         "C3_correct_C0_wrong_items": [i for i in ids if score[i]["C3"] == "correct" and score[i]["C0"] != "correct"]}
    with open(os.path.join(OUT, "report_c3.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
