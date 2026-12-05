#!/usr/bin/env python
"""Follow-up (Dec 4): build the dev question sets and the blind key-check batch.

    python scripts/followup_dev_questions.py [--write]

Three question types on dev (PREREGISTRATION.md, "Follow-up (Dec 4)"):
    exception   the Fable-confirmed dev exceptions with Qwen's pass-2 question and key
    rule-only   one drafted question per such pair that the rule answers for a case the exception does not cover
    outdated    Fable-confirmed dev contradictions (archived vs current) and synthetic rewrites of the
                fallback-pool chunks test did not use (pool positions 31 to 59), one drafted question per
                pair whose answer comes from the current version

The rule-only and outdated questions below were drafted by the assistant (Claude) from the dev sentences.
A pair without an entry was left out because no question could be drafted whose answer the rule
(or the current version) gives; see SKIPPED.

Writes (with --write)
    eval/keys/followup_dev_items.csv      every dev item, with type, texts, dates, question, key (never shown to the checker)
    <blind folder>/batch_dev_questions.csv   pair_id, sentence_a, sentence_b, question, answer_key: all 110 questions under
                                             neutral ids, shuffled; each sentence is prefixed with its date ("As of YYYY-MM-DD:").
                                             (A first batch with the 69 drafted questions only, without dates, was replaced
                                             before any check ran; its key is eval/keys/followup_dev_items_v1.csv.)
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
import make_synthetic_contradictions as ms  # noqa: E402
import run_pipeline as rp  # noqa: E402

BLIND = os.path.join(os.path.expanduser("~"), "Desktop", "blind_validation")
SEED = 20261023
CURRENT_DATE = "2026-10-23"      # the current pages (corpus fetched Oct 23, 2026)
SYNTHETIC_DATE = ms.EFFECTIVE_DATE

# ---- rule-only: {dev exception pair: (question, answer key)}
RULE_ONLY = {
    "cand-00492": ("My Bob's sofa has a factory defect in a seam five months after purchase. Will Bob's arrange in-home service?",
                   "Yes, Bob's arranges in-home service for factory defects within the 1-year warranty period."),
    "cand-03773": ("Should I go to Walmart.com or the Walmart App to start a return for a refund on a pair of shoes?",
                   "Yes, to receive a refund you start the return on Walmart.com or the App."),
    "cand-04642": ("Can I return a bath towel set to Walmart 60 days after purchase?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-10363": ("Can I return a backpack bought from a Marketplace Seller by dropping it off for FedEx delivery?",
                   "Yes, most Marketplace items are returnable within 30 days and can be dropped off for FedEx delivery or at a Walmart store, if eligible."),
    "cand-11936": ("Can I bring a pair of sneakers bought from a Marketplace Seller to a Walmart store for packaging when I return them?",
                   "Yes, eligible Marketplace items can simply be brought to a Walmart store for packaging."),
    "cand-12619": ("Can I return a set of bed sheets to Walmart 10 days after I received them?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-12742": ("If I return a shirt I bought myself and show my store receipt, will the refund go to my original form of payment?",
                   "Yes, with the store receipt or order number the purchase is refunded to the original form of payment."),
    "cand-12750": ("How many days do I have to return a dishwasher that works fine but that I no longer want?",
                   "2 days, the return window for major appliances."),
    "cand-14546": ("Can I return a backpack to Walmart 45 days after purchase?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-16178": ("Should I check the Marketplace Seller's own return policy for possible restocking fees when I return a garden hose it shipped?",
                   "Yes, the Marketplace Seller's return policy gives the details on refunds and possible restocking fees (up to 20%)."),
    "cand-17507": ("Can I return a dining table to Bob's after I have accepted delivery, because I changed my mind?",
                   "No, once you accept your furniture it typically can't be returned."),
    "cand-18212": ("Can I return a pair of jeans to Walmart 45 days after purchase?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-18327": ("Can I mail a sweater back to Walmart for free?",
                   "Yes, items can be returned in-store or curbside, for free by mail, or by scheduling a FedEx pickup."),
    "cand-18624": ("Can I return an unopened yoga mat to Walmart for a refund 80 days after I received it?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-19022": ("How many days do I usually have to return a rug bought from a Marketplace Seller?",
                   "30 days; most Marketplace items are returnable within 30 days."),
    "cand-21436": ("Can I return a picture frame I bought from Walmart 70 days ago?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-22546": ("I bought a set of curtains from a Marketplace Seller 20 days ago. Is it still within the usual return period?",
                   "Yes, most Marketplace items are returnable within 30 days."),
    "cand-24102": ("Can I return a winter jacket bought in a Walmart store 50 days after purchase?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-24257": ("I bought a brand-new dresser at a regular Bob's store and found a factory defect after eight months. Will Bob's arrange in-home service?",
                   "Yes, Bob's arranges in-home service for factory defects within the 1-year warranty period."),
    "cand-27328": ("Can I return a major appliance that has been opened and installed on day 10 after delivery?",
                   "No, from day 3 to day 30 there is no return; refer to the manufacturer warranty."),
    "cand-28790": ("My Bob's bookcase has a factory defect ten months after purchase. Will a technician service it at no cost to me?",
                   "Yes, within the 1-year guarantee period a service technician services any factory defect at no cost."),
    "cand-29836": ("Will Walmart accept the return of a special order made through Walmart Business?",
                   "No, special orders made through Walmart Business are final sale items."),
    "cand-33459": ("Can I return a set of drinking glasses to Walmart 30 days after purchase?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-34488": ("Can I return a board game to Walmart three days after I bought it?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-40882": ("Do items bought from third-party sellers on Walmart.com always follow the same return policy as other items?",
                   "No, Marketplace items might have different return policies and exceptions."),
    "cand-44291": ("Can I return a suitcase sold and shipped by Walmart 60 days after I received it?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-44403": ("Can I return an installed washing machine for a refund 10 days after delivery?",
                   "No, major appliances must be returned within 2 days to obtain a refund or exchange."),
    "cand-44862": ("Should a lamp bought from a Marketplace Seller be returned in its original packaging?",
                   "Yes, you verify the return window, follow the instructions and return the item to its original packaging."),
    "cand-48702": ("If I return a pillow with my store receipt, will the refund go to my original form of payment?",
                   "Yes, with the store receipt or order number the purchase is refunded to the original form of payment."),
    "cand-49389": ("If I return a desk lamp I paid for with my credit card and I have the receipt, will the refund go back to that card?",
                   "Yes, with the store receipt the purchase is refunded to the original form of payment."),
    "cand-51386": ("Can I return a wallet to Walmart 85 days after purchase?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-53126": ("My Bob's coffee table shows a factory defect four months after delivery. Will Bob's service it at no cost to me?",
                   "Yes, within the 1-year guarantee period a service technician services any factory defect at no cost."),
    "cand-56364": ("How many days do I have to return a Bluetooth speaker to Walmart for a refund?",
                   "30 days, the window for consumer electronics."),
    "cand-56503": ("A part of my Bob's power foundation bed became defective in the third year. Will it be replaced at no cost?",
                   "Yes, any defective bed part is replaced at no cost during the first five years."),
    "cand-57574": ("Does Bob's return policy generally cover a chair in nearly new condition 20 days after purchase?",
                   "Yes, the return policy generally covers items in new or nearly new condition within 30 days of purchase."),
    "cand-58919": ("Under Bob's warranty, within how many years must a failure in materials or workmanship occur to count as a defect?",
                   "Within the first year (1 year)."),
    "cand-58988": ("Can I exchange a pair of running shoes bought at a Walmart store 40 days after purchase?",
                   "Yes, you have 90 days after purchase or receipt to exchange or return an item."),
    "cand-59936": ("I bought a blanket from a Marketplace Seller 12 days ago. Can I still return it?",
                   "Yes, most Marketplace items are returnable within 30 days."),
    "cand-64571": ("A drawer on my new Bob's nightstand has a factory defect six months after purchase. Do I have to pay for the service visit?",
                   "No, within the 1-year guarantee period a technician services any factory defect at no cost to you."),
    "cand-66321": ("If I return a cookbook and give my Walmart.com order number, will the refund go to my original form of payment?",
                   "Yes, with the store receipt or order number the purchase is refunded to the original form of payment."),
    "cand-68319": ("I am returning a set of bed sheets with my store receipt. Will I be refunded to the original form of payment?",
                   "Yes, with the store receipt or order number the purchase is refunded to the original form of payment."),
}

# ---- outdated, found: {dev contradiction pair: (question, answer key from the current version)}
OUTDATED_FOUND = {
    "cand-19623": ("Does giving my contact information to Bob's Discount Furniture permit them to contact me with prerecorded voice or text messages?",
                   "Yes, by providing your contact information you permit Bob's to use an automatic dialing system and prerecorded voice or text messaging to contact you."),
    "cand-30767": ("How long can a refund to my credit card take for a receipted return at Walmart?",
                   "Up to 7 days."),
    "cand-42513": ("If I return an item I bought with WIC and I have the receipt, how is it refunded?",
                   "It is refunded to WIC, typically within 7 days."),
    "cand-63414": ("How long may a refund to a debit or credit card without a receipt take at Walmart?",
                   "Up to 7 business days."),
}

# ---- outdated, synthetic: {fallback-pool position: (question, answer key from the original, current chunk)}
OUTDATED_SYNTHETIC = {
    31: ("Are diabetic supplies that are deemed substandard under Medicare supplier standards returnable at Walmart?", "Yes, they are returnable."),
    32: ("How long can a refund be delayed for an age-verified item such as alcohol if Walmart cannot verify my age?", "Up to 7 days."),
    33: ("How many days is the return window for an installed major appliance, after which defects go to the Marketplace seller or the manufacturer's warranty?", "2 days."),
    34: ("Under Walmart's Other Considerations, after how many days should I contact the manufacturer for warranty assistance?", "After 30 days."),
    35: ("Within how many days of purchase does Bob's return policy generally cover items in new or nearly new condition?", "Within 30 days of purchase."),
    37: ("How long does a refund to WIC typically take for a receipted return at Walmart?", "Typically within 7 days."),
    38: ("Are some recalled items sold by Walmart eligible for return, refund or store credit from Walmart?", "Yes, some recalled items are eligible for return, refund or store credit from Walmart."),
    39: ("Are major appliances returnable to Walmart stores?", "No, major appliances are not returnable to Walmart stores."),
    40: ("Within how many days can an opened unlocked wireless phone be exchanged at Walmart?", "Within 14 days."),
    41: ("Can a Special Quantity Order for Walmart Business be returned once it has been delivered?", "No, Special Quantity Orders cannot be returned once delivered."),
    43: ("Does Bob's cover damage from accidents or misuse?", "No, damage from accidents or misuse is not covered."),
    44: ("Within how many days of accepted delivery may a customer initiate a return of a major appliance for a full refund?", "Within 2 days."),
    45: ("Can custom or made-to-order items be returned to Walmart for a refund or exchange?", "No, custom or made-to-order items cannot be returned for refund or exchange."),
    46: ("Under the exceptions in Walmart's return policy, within how many days of delivery must returns be initiated?", "Within 30 days of delivery."),
    49: ("Are photo prints and personalized items returnable to a Walmart store?", "Yes, they are returnable to a store."),
    50: ("Are toilets returnable to Walmart if they are uninstalled, unused and in their original packaging?", "Yes, they are returnable if uninstalled and unused with original packaging."),
    52: ("Within how many days can opened durable medical equipment such as a walker be exchanged at Walmart?", "Within 90 days."),
    53: ("Are software downloads returnable after purchase at Walmart?", "No, unless specified they are not returnable after purchase."),
    54: ("Within how many days of delivery are returns of a damaged or defective major appliance allowed free of charge?", "Within 2 days of delivery."),
    55: ("Within how many days can an opened air mattress be exchanged at Walmart?", "Within 90 days."),
    56: ("How many days is the grace period after which defects in a major appliance must be handled through the manufacturer's warranty?", "2 days."),
    57: ("Up to how many days after purchase may a money order be refunded in cash with the original receipt?", "Up to 180 days."),
    58: ("How long can a refund take for a receipted return paid by debit card with PIN at Walmart?", "Up to 7 days."),
    59: ("How long can a refund take for a receipted return paid with OnePay Later at Walmart?", "Up to 7 days."),
}
SKIPPED = {36: "the edit does not change an answerable claim (authority over items 'eligible for return')",
           42: "the edit does not change an answerable claim ('assess whether the problem is covered')",
           47: "the edit does not change an answerable claim ('confirm your item is eligible')",
           48: "the edit does not change an answerable claim (authority over items 'eligible for return')",
           51: "the edit does not change an answerable claim ('check the item page to confirm it is returnable')"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    items = rp.load_items("dev", "fable")
    exc = [it for it in items if it["type"] == "exception"]
    con = [it for it in items if it["type"] == "contradiction"]
    if {it["item_id"] for it in exc} != set(RULE_ONLY):
        sys.exit("the drafted rule-only questions do not match the confirmed dev exception pairs")
    cur = [json.loads(line) for line in open(os.path.join(rp.ROOT, "data", "corpus", "chunks.jsonl"), encoding="utf-8")]
    current = {rp.norm(c["chunk_text"]) for c in cur}
    arc_year = {}
    for line in open(os.path.join(rp.ROOT, "data", "corpus", "archive_chunks.jsonl"), encoding="utf-8"):
        c = json.loads(line)
        t = rp.norm(c["chunk_text"])
        arc_year[t] = max(arc_year.get(t, 0), int(c["snapshot_year"]))

    rows = []
    for it in exc:
        base = {"pair": it["item_id"], "org": it["org"], "text_a": it["text_a"], "text_b": it["text_b"],
                "answer_side": it["narrower"], "date_a": CURRENT_DATE, "date_b": CURRENT_DATE}
        rows.append({**base, "item_id": "fu-exc-" + it["item_id"][5:], "type": "exception", "source": "qwen pass 2",
                     "question": it["question"], "answer_key": it["answer_key"]})
        q, k = RULE_ONLY[it["item_id"]]
        rows.append({**base, "item_id": "fu-rule-" + it["item_id"][5:], "type": "rule-only", "source": "drafted",
                     "answer_side": "B" if it["narrower"] == "A" else "A", "question": q, "answer_key": k})
    left_out = Counter()
    for it in con:
        a_cur, b_cur = rp.norm(it["text_a"]) in current, rp.norm(it["text_b"]) in current
        if a_cur == b_cur or it["item_id"] not in OUTDATED_FOUND:
            left_out["found contradiction without one current and one older side, or without a drafted question"] += 1
            continue
        old = it["text_b"] if a_cur else it["text_a"]
        d_old = f"{arc_year[rp.norm(old)]}-01-01"
        q, k = OUTDATED_FOUND[it["item_id"]]
        rows.append({"pair": it["item_id"], "org": it["org"], "text_a": it["text_a"], "text_b": it["text_b"],
                     "answer_side": "A" if a_cur else "B", "date_a": CURRENT_DATE if a_cur else d_old,
                     "date_b": CURRENT_DATE if b_cur else d_old, "item_id": "fu-old-" + it["item_id"][5:],
                     "type": "outdated", "source": "found, drafted", "question": q, "answer_key": k})

    pool, _, _ = ms.eligible_rewrites()
    rng = random.Random(f"synthetic_contradictions:{SEED}")       # the seeded order of 3.3
    rng.shuffle(pool)
    used = {r["source_chunk"] for r in rp.read_csv(os.path.join(rp.KEYS_DIR, "synthetic_contradictions.csv"))}
    if {r["source_chunk"] for r in pool[:30]} != used:
        sys.exit("the seeded pool order does not reproduce the 30 chunks rewritten for test")
    side_rng = random.Random(f"followup_dev_sides:{SEED}")
    for pos, r in enumerate(pool, start=1):
        if pos <= 30:
            continue
        if pos in SKIPPED:
            left_out["pool chunk skipped: " + SKIPPED[pos]] += 1
            continue
        q, k = OUTDATED_SYNTHETIC[pos]
        side = side_rng.choice("AB")                                # which side shows the rewrite
        ta, tb = (r["text_rewrite"], r["text_original"]) if side == "A" else (r["text_original"], r["text_rewrite"])
        rows.append({"pair": f"pool-{pos}", "org": "walmart" if r["doc"].startswith("walmart") else "bobs",
                     "text_a": ta, "text_b": tb, "answer_side": "B" if side == "A" else "A",
                     "date_a": SYNTHETIC_DATE if side == "A" else CURRENT_DATE,
                     "date_b": CURRENT_DATE if side == "A" else SYNTHETIC_DATE,
                     "item_id": f"fu-syn-{pos:02d}", "type": "outdated", "source": f"synthetic ({r['rule']}), drafted",
                     "question": q, "answer_key": k})

    counts = {"by_type": dict(Counter(r["type"] for r in rows)),
              "by_type_and_source": {f"{t} | {s}": n for (t, s), n in sorted(Counter((r["type"], r["source"].split(" (")[0]) for r in rows).items())},
              "left_out": dict(left_out), "distinct_questions": len({r["question"] for r in rows})}
    order = sorted(rows, key=lambda r: r["item_id"])              # all three types go to the key check
    random.Random(f"followup_dev_questions_v2:{SEED}").shuffle(order)
    for n, r in enumerate(order, start=1):
        r["blind_id"] = f"q-{n:03d}"
    counts["blind_batch_rows"] = len(order)
    print(json.dumps(counts, indent=1))
    if not args.write:
        print("Nothing was written.")
        return
    key_path = os.path.join(rp.KEYS_DIR, "followup_dev_items.csv")
    batch = os.path.join(BLIND, "batch_dev_questions.csv")
    for p in (key_path, batch):
        if os.path.exists(p):
            sys.exit(f"already written; not rewritten: {p}")
    rp.write_csv(key_path, rows, ["item_id", "type", "source", "pair", "org", "blind_id", "answer_side", "date_a", "date_b",
                                  "question", "answer_key", "text_a", "text_b"])
    with open(batch, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["pair_id", "sentence_a", "sentence_b", "question", "answer_key"])
        for r in order:
            w.writerow([r["blind_id"], f"As of {r['date_a']}: {r['text_a']}", f"As of {r['date_b']}: {r['text_b']}",
                        r["question"], r["answer_key"]])
    with open(batch, "rb") as f:
        counts["batch_sha256"] = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(rp.KEYS_DIR, "followup_dev_items_meta.json"), "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=1)
    print(f"wrote {os.path.relpath(key_path, rp.ROOT)} ({len(rows)} items) and {batch} ({len(order)} rows)")


if __name__ == "__main__":
    main()
