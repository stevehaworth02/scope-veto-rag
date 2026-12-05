#!/usr/bin/env python
"""Build material for C2's closed condition vocabulary (pre-registration 4.3)
from DEV sentences only.

    python scripts/c2_build_vocabulary.py open     open extraction over every distinct sentence in dev pairs
    python scripts/c2_build_vocabulary.py counts   how often each (key, value) was produced
    python scripts/c2_build_vocabulary.py write    write eval/c2_vocabulary.json and eval/c2_extraction_prompt.md

`open` asks the extractor (Gemma 4 12B, greedy, JSON) for each sentence's scope
conditions with a fixed set of keys and free-text values (thinking off). The closed vocabulary
in eval/c2_vocabulary.json is then written by hand from these counts: values are
merged and renamed, never added from any sentence outside dev pairs. The test
split is never read: sentences come from eval/keys/candidates.csv rows whose
split is dev.

Cache: eval/cache/pipeline/c2_open.jsonl (one record per sentence; resumable).
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import read_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = "gemma4:12b-it-q4_K_M"
SEED = 20261023
CACHE = os.path.join(ROOT, "eval", "cache", "pipeline", "c2_open.jsonl")
KEYS = ["item_category", "item_state", "seller", "purchase_channel", "return_method", "receipt",
        "payment_method", "customer", "timing", "location", "other"]

SYSTEM = """\
You read one provision from a retailer's return or warranty policy. The provision may begin with its section headings, each followed by a colon; the headings are part of the provision.

List the conditions that limit which cases the provision applies to. A condition answers one of these questions:
- item_category: which kind of item or service
- item_state: what state the item is in (opened, unopened, used, installed, damaged, defective, assembled, and so on)
- seller: who sold or shipped it (the retailer itself, a marketplace seller)
- purchase_channel: where it was bought (store, online, business account)
- return_method: how or where it is returned (in store, by mail, pickup)
- receipt: with or without a receipt or proof of purchase
- payment_method: how it was paid for
- customer: which customers (members, original purchaser, and so on)
- timing: when it was bought or when the case arises (holiday period, after the return window, and so on)
- location: where the customer or delivery is
- other: any other limit on the cases

Do not list what the provision says happens in those cases: the length of a return window, a refund, an exchange, a fee, final sale status, what is covered. That is the claim, not a condition. A provision that applies to purchases in general has no conditions: return an empty list.

Each value is one to four lowercase words, singular where possible, with no numbers of days. If the provision names several items, give one item_category condition per item.

Answer with JSON: {"conditions": [{"key": "...", "value": "..."}]}"""

SCHEMA = {
    "type": "object",
    "properties": {"conditions": {"type": "array", "items": {
        "type": "object",
        "properties": {"key": {"type": "string", "enum": KEYS}, "value": {"type": "string"}},
        "required": ["key", "value"]}}},
    "required": ["conditions"],
}


def dev_sentences():
    split = {r["item_id"]: r["split"] for r in read_csv(os.path.join(ROOT, "eval", "keys", "split.csv"))}
    texts = set()
    for r in read_csv(os.path.join(ROOT, "eval", "keys", "candidates.csv")):
        if split[r["item_id"]] == "dev":
            texts.add(r["text_a"])
            texts.add(r["text_b"])
    return sorted(texts)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache():
    out = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                out[rec["text_sha256"]] = rec
    return out


def query(text):
    body = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 0, "top_k": 1, "seed": SEED, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]}
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    raw = r.json()["message"]["content"]
    rec = {"text_sha256": sha(text), "text": text, "model": MODEL, "raw": raw, "conditions": None, "error": None}
    try:
        rec["conditions"] = [{"key": c["key"], "value": " ".join(c["value"].lower().split())}
                             for c in json.loads(raw)["conditions"]]
    except Exception as e:
        rec["error"] = f"{e.__class__.__name__}: {e}"[:300]
    return rec


def cmd_open(args):
    texts = dev_sentences()
    cache = load_cache()
    todo = [t for t in texts if sha(t) not in cache]
    if args.limit:
        todo = todo[:args.limit]
    print(f"distinct sentences in dev pairs: {len(texts)}; cached {len(texts) - len(todo)}; to run {len(todo)}", flush=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for n, rec in enumerate(pool.map(query, todo), start=1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    print("done")


def cmd_counts(args):
    cache = load_cache()
    counts = Counter()
    for rec in cache.values():
        for c in rec["conditions"] or []:
            counts[(c["key"], c["value"])] += 1
    print(f"sentences: {len(cache)}; errors: {sum(bool(r['error']) for r in cache.values())}; "
          f"with no condition: {sum(r['conditions'] == [] for r in cache.values())}; distinct (key, value): {len(counts)}")
    for k in KEYS:
        vals = sorted(((n, v) for (kk, v), n in counts.items() if kk == k), reverse=True)
        print(f"\n{k} ({len(vals)} values, {sum(n for n, _ in vals)} uses)")
        print("  " + "; ".join(f"{v} {n}" for n, v in vals[:args.top]))


# ---------------------------------------------------------------------------
# Closed vocabulary (written by hand from the open-pass counts; dev sentences only)

MIN_USES = 3   # an item category enters the vocabulary if the open pass produced it at least this often
ITEM_ALIASES = {   # open-pass value -> vocabulary value; "" drops it (it belongs to another key)
    "wic/snap eligible item": "wic or snap eligible item", "wic eligible item": "wic or snap eligible item",
    "wic-eligible item": "wic or snap eligible item", "snap eligible item": "wic or snap eligible item",
    "wic approved food": "wic or snap eligible item",
    "luxury product": "luxury item", "luxury watch": "luxury item",
    "electronics": "consumer electronics",
    "service item": "service", "tech service product": "tech service",
    "applecare+": "protection plan", "walmart protection plan": "protection plan",
    "pc": "pc or pc component", "pc component": "pc or pc component",
    "accessories": "accessory", "accessory item": "accessory",
    "loose gem": "gem", "gemstone": "gem",
    "air bed": "air mattress", "appliance": "major appliance",
    "item with rechargeable battery": "rechargeable battery item", "rechargeable battery": "rechargeable battery item",
    "marketplace item": "", "marketplace collectible": "collectible", "walmart private brand item": "private brand item",
    "oversized item": "freight or oversized item", "heavy item": "freight or oversized item",
    "freight item": "freight or oversized item", "flammable liquid": "hazardous material",
    "frozen item": "fresh or frozen food", "produce": "fresh or frozen food", "meat": "fresh or frozen food",
    "deli": "fresh or frozen food", "dairy": "fresh or frozen food", "bakery": "fresh or frozen food",
    "fresh flower": "fresh or frozen food", "perishable": "fresh or frozen food",
    "tree": "perennial, shrub or tree", "shrub": "perennial, shrub or tree", "perennial": "perennial, shrub or tree",
    "bb gun": "air gun", "airsoft gun": "air gun", "ammunition": "firearm or ammunition", "firearm": "firearm or ammunition",
    "photo print": "photo or personalized item", "photo product": "photo or personalized item",
    "personalized item": "photo or personalized item",
    "video game download card": "digital product", "video on demand": "digital product", "software download": "digital product",
    "prepaid gaming card": "prepaid or gift card", "prepaid cell phone card": "prepaid or gift card",
    "gift card": "prepaid or gift card", "sim card": "prepaid or gift card",
    "electric scooter": "electric scooter or hoverboard", "hoverboard": "electric scooter or hoverboard",
    "verizon postpaid wireless phone": "wireless phone", "snow tire": "tire",
    "power bob ultra": "power base", "power bob essential": "power base", "power bob elite": "power base",
    "auburn adjustable base": "power base", "power foundation mechanism": "power base", "foundation": "power base",
    "massage motor": "electrical component", "drive motor": "electrical component",
    "preowned watch": "preowned luxury item", "preowned shoes": "preowned luxury item",
    "preowned jewelry": "preowned luxury item", "preowned apparel": "preowned luxury item",
    "preowned accessory": "preowned luxury item",
    "strip": "diabetic supply", "meter": "diabetic supply", "syringe": "diabetic supply",
    "pseudoephedrine": "restricted medication", "phenylpropanolamine": "restricted medication",
    "prescription medication": "restricted medication", "medical device": "restricted medication",
    "prescription contact": "contacts or glasses", "prescription glasses": "contacts or glasses",
    "pregnancy test": "home test kit", "ovulation test": "home test kit", "vibrator": "sex toy",
    "reloadable credit card": "financial service", "money order": "financial service", "money transfer": "financial service",
    "pillow protector": "accessory", "mattress protector": "accessory",
    "toilet bowl": "toilet or urinal", "toilet": "toilet or urinal", "urinal": "toilet or urinal",
    "wine refrigerator": "small appliance", "dorm size refrigerator": "small appliance",
    "ac unit": "cooling or heating equipment", "shoes": "apparel", "watch": "jewelry",
    "cooling & heating": "cooling or heating equipment", "hazmat item": "hazardous material",
    "home service product": "home service", "luxury good": "luxury item", "contact lens": "contacts or glasses",
    "home diagnostic testing kit": "home test kit", "lancet": "diabetic supply", "lancet device": "diabetic supply",
    "ephedrine": "restricted medication", "downloadable software": "digital product", "electronic game": "digital product",
    "large item": "freight or oversized item", "debit card": "", "gift": "", "food": "fresh or frozen food",
    "branded gift card": "prepaid or gift card", "floorcare": "vacuum", "bed part": "furniture",
    "mattress set": "mattress",   # revision 1
}
FIXED = {
    "item_state": ["unopened", "opened", "new", "used", "unused", "installed", "uninstalled", "mounted", "unmounted",
                   "assembled", "disassembled", "damaged", "undamaged", "defective", "original packaging", "worn",
                   "altered", "activated", "not activated", "completed service", "recalled", "lost",
                   "above a price threshold", "floor model or as-is"],
    "seller": ["the retailer", "marketplace seller", "manufacturer", "service provider"],
    "purchase_channel": ["store", "online", "business account", "outlet"],
    "return_method": ["in store", "by mail", "pickup"],
    "receipt": ["with receipt", "without receipt", "gift receipt"],
    "payment_method": ["cash or check", "credit card", "debit card", "gift card or store balance", "ebt", "wic",
                       "snap", "paypal", "financing", "other payment method"],
    "customer": ["original purchaser", "member", "business customer", "wic or snap customer", "plan holder",
                 "store card holder"],
    "timing": ["holiday period", "after the return window",
               "within the warranty period", "after the warranty period", "before delivery", "after delivery"],
    "location": ["non-contiguous us state or territory", "a named us state", "store without an auto care center",
                 "outside the delivery area"],
    "other": ["health or safety risk", "suspected fraud or abuse", "purchased with wic or snap",
              "not purchased with wic or snap"],
}
VOCAB_PATH = os.path.join(ROOT, "eval", "c2_vocabulary.json")
PROMPT_PATH = os.path.join(ROOT, "eval", "c2_extraction_prompt.md")

# Few-shot examples: (prefix of a dev sentence, conditions). The full sentence is copied from the dev set.
EXAMPLES = [
    ("Return Policy: To exchange or return an item, here is what you need to know: You have 90 days after purchase", {}),
    ("Return Policy: Shortened Refund Windows & Exceptions: Certain items must be returned within below number of days to obtain a refund or exchange: 14 Days: Most Wireless Phones",
     {"item_category": ["wireless phone"]}),
    ("Return Policy: Large Items: Unopened, uninstalled, undamaged major appliances in original, factory sealed packaging",
     {"item_category": ["major appliance"], "item_state": ["unopened", "uninstalled", "undamaged", "original packaging"]}),
    ("Return Policy: Large Items: Returns of major appliances sold on Walmart’s Marketplace may be subject to",
     {"item_category": ["major appliance"], "seller": ["marketplace seller"]}),
    ("Return Policy: Exchange Only Items: Some products if opened or used can only be exchanged for an exact or similar item as follows: Unlocked opened wireless phones",
     {"item_category": ["wireless phone"], "item_state": ["opened"]}),
    ("Return Policy: Our Guarantees: Extended Holiday Returns: Most items purchased between October 01 through December 31",
     {"timing": ["holiday period"]}),
    ("Return Policy: Other Considerations: Tires: New tires that have not been mounted or installed are returnable to any store",
     {"item_category": ["tire"], "item_state": ["new", "unmounted", "uninstalled"], "return_method": ["in store"]}),
    ("Return Policy: Our Guarantees: *Perishable Online Orders cannot be returned by mail.",
     {"item_category": ["fresh or frozen food"], "purchase_channel": ["online"], "return_method": ["by mail"]}),
    ("Return Policy: Receipted Returns: Refunds processed back to a debit/credit card without a receipt may take",
     {"receipt": ["without receipt"], "payment_method": ["credit card", "debit card"]}),
    ("Accessory Items: Accessories may be returned for a full refund within 3 days of receipt",
     {"item_category": ["accessory"]}),
    ("Bob’s Discount Furniture General Warranty: Mattresses and motion furniture may carry additional factory guarantees.",
     {"item_category": ["mattress", "motion furniture"]}),
    ("Return Policy: Our Guarantees: To receive a refund, go to Walmart.com or the App to start the return.", {}),   # revision 1
]

PROMPT_HEAD = """\
You read one provision from a retailer's return or warranty policy. The provision may begin with its section headings, each followed by a colon; the headings are part of the provision.

Record the conditions that limit which cases the provision applies to: which items, in what state, sold by whom, bought where, returned how, with or without a receipt, paid for how, by which customers, when, and where. Do not record what the provision says happens in those cases (the length of a return window, a refund, an exchange, a fee, final sale status, what is covered): that is the claim, not a condition.

Rules:
- Use only the values listed below. If a condition in the provision has no listed value, leave it out.
- A provision that applies to purchases in general has no conditions: every list is empty.
- If the provision names several kinds of item, list each one that has a value.
- A number of days or a deadline is part of the claim, not a timing condition. Use a timing value only when the provision applies to a period (for example purchases made in the holiday period, or cases after the return window has passed).
- "Marketplace" items are items sold by a marketplace seller: record that under seller, not item_category.
- Record a condition only when the provision states it. Do not infer conditions from other parts of the policy.
- Instructions on how to make a return or get a refund (where to go, which website or app to use, what to bring or provide, whom to contact) are part of the claim, not conditions. Record receipt, return_method, purchase_channel or payment_method only when the provision is about that case as opposed to other cases (for example returns made without a receipt, items bought online, refunds to a credit card).
- Words that only say when the claim starts or ends ("once you accept delivery", "upon delivery", "within the return window", "within the required timeframe") are part of the claim, not timing conditions.
- Record a customer value only when the provision applies to that kind of customer and not to others. A provision that merely mentions a card, a plan or a membership has no customer condition.
- Whenever the provision or its headings name a kind of item that has a listed value, record it (money orders and money transfers are a financial service).

Allowed values:
"""
PROMPT_TAIL = """
Answer with JSON that has exactly these keys, each a list of allowed values (possibly empty): {keys}.

Examples:
"""


def cmd_write(args):
    if os.path.exists(VOCAB_PATH) or os.path.exists(PROMPT_PATH):
        sys.exit("eval/c2_vocabulary.json or eval/c2_extraction_prompt.md exists; delete both to rebuild before the freeze")
    cache = load_cache()
    counts = Counter()
    for rec in cache.values():
        for c in rec["conditions"] or []:
            if c["key"] == "item_category":
                v = ITEM_ALIASES.get(c["value"], c["value"])
                if v:
                    counts[v] += 1
    items = sorted(v for v, n in counts.items() if n >= MIN_USES)
    vocab = {"item_category": items, **FIXED}
    sentences = [r["text"] for r in cache.values()]
    shots = []
    for prefix, conds in EXAMPLES:
        match = sorted(t for t in sentences if t.startswith(prefix))
        if not match:
            sys.exit(f"few-shot example not found among dev sentences: {prefix[:70]}")
        for k, vals in conds.items():
            for v in vals:
                if v not in vocab[k]:
                    sys.exit(f"few-shot value not in vocabulary: {k}={v}")
        shots.append((match[0], {k: conds.get(k, []) for k in KEYS}))
    prompt = PROMPT_HEAD
    for k in KEYS:
        prompt += f"- {k}: " + "; ".join(vocab[k]) + "\n"
    prompt += PROMPT_TAIL.format(keys=", ".join(KEYS))
    for text, conds in shots:
        prompt += f"\nProvision:\n{text}\nAnswer:\n{json.dumps(conds, ensure_ascii=False)}\n"
    with open(VOCAB_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"built_from": "open extraction over the distinct sentences of dev pairs (eval/cache/pipeline/c2_open.jsonl)",
                   "item_category_rule": f"open-pass values produced at least {MIN_USES} times after the alias merges in "
                                         "scripts/c2_build_vocabulary.py; the other keys' values are written by hand from the counts",
                   "n_dev_sentences": len(cache), "keys": KEYS, "values": vocab}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    with open(PROMPT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(prompt)
    print(f"vocabulary: {sum(len(v) for v in vocab.values())} values ({len(items)} item categories) -> eval/c2_vocabulary.json")
    print(f"prompt with {len(shots)} dev examples -> eval/c2_extraction_prompt.md  sha256 {sha(prompt)[:16]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("open")
    o.add_argument("--parallel", type=int, default=4)
    o.add_argument("--limit", type=int)
    c = sub.add_parser("counts")
    c.add_argument("--top", type=int, default=400)
    sub.add_parser("write")
    args = ap.parse_args()
    {"open": cmd_open, "counts": cmd_counts, "write": cmd_write}[args.cmd](args)


if __name__ == "__main__":
    main()
