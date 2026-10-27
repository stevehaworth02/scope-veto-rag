#!/usr/bin/env python
"""AI-assisted annotator (pre-registration 3.1 / 3.4), local open-weight model, two passes.

    python scripts/annotate.py timing   --items eval/keys/pilot_items.csv          # runtime only, outputs discarded
    python scripts/annotate.py run      --items eval/keys/pilot_items.csv --tag pilot
    python scripts/annotate.py run      --items eval/keys/candidates_items.csv --tag candidates
    python scripts/annotate.py selfcheck --items eval/keys/candidates_items.csv --tag candidates --seed 20261023

Pass 1 (eval/annotation_prompt.md) outputs only {"label", "narrower_side"}.
Pass 2 (eval/annotation_prompt_pass2.md) drafts {"question", "answer_key"} for
pairs that pass 1 labeled Exception. Both passes are cached in
eval/cache/annotations.jsonl keyed by (pass, item_id, model id, prompt sha256,
sha256 of the two texts; records without a text hash, from the v0 calibration
run, are keyed without it)
and are never re-queried; there is no --force.

Backend (eval/annotator.json): "ollama" (default; local, free, pinned model tag + digest)
or "anthropic" (only for the pre-registered Haiku fallback in 3.4; refuses without --approved).

Decoding (ollama): temperature 0 (greedy, top_k 1), fixed seed, JSON-schema-
constrained output, thinking fixed by the config ("think": false), context
num_ctx. Requests are issued concurrently from `parallel` worker threads
(set equal to the server's OLLAMA_NUM_PARALLEL); the system prompt is byte-
identical across items so the server reuses it as a cached prefix.

The annotator sends ONLY text_a and text_b (and, in pass 2, the narrower side
from pass 1). It never sees item type, narrowing tags, sources, NLI/C1/C2
outputs, or human labels.

`timing` runs both passes into memory only, prints seconds per item and a
projection, and writes nothing; it never prints a label. `selfcheck` re-runs
a seeded fraction of pass 1 into a separate cache and reports agreement with
the frozen labels, recording the parallel setting so batching-induced
nondeterminism, if any, is visible.

Outputs
    eval/cache/annotations.jsonl             frozen outputs, both passes
    eval/cache/ai_labels_<tag>.csv           item_id, label, narrower_side, note, question, answer_key
    eval/cache/annotations_selfcheck.jsonl   self-consistency outputs; eval/cache/selfcheck_<tag>.json report
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import cohen_kappa, key, parse_label, read_csv, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT_FILES = {1: os.path.join(ROOT, "eval", "annotation_prompt.md"),
                2: os.path.join(ROOT, "eval", "annotation_prompt_pass2.md")}
CONFIG_FILE = os.path.join(ROOT, "eval", "annotator.json")
CACHE_DIR = os.path.join(ROOT, "eval", "cache")
CACHE_FILE = os.path.join(CACHE_DIR, "annotations.jsonl")
SELFCHECK_FILE = os.path.join(CACHE_DIR, "annotations_selfcheck.jsonl")
LABEL_COLUMNS = ["item_id", "label", "narrower_side", "note", "question", "answer_key"]
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

SCHEMAS = {
    1: {"type": "object",
        "properties": {"label": {"type": "string", "enum": ["Exception", "Contradiction", "Restatement", "No conflict"]},
                       "narrower_side": {"type": "string", "enum": ["A", "B", ""]}},
        "required": ["label", "narrower_side"], "additionalProperties": False},
    2: {"type": "object",
        "properties": {"question": {"type": "string"}, "answer_key": {"type": "string"}},
        "required": ["question", "answer_key"], "additionalProperties": False},
}


def load_prompt(pass_no):
    with open(PROMPT_FILES[pass_no], encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"<<<SYSTEM\n(.*?)\nSYSTEM>>>", text, re.S)
    if not m:
        sys.exit(f"{os.path.basename(PROMPT_FILES[pass_no])}: no <<<SYSTEM ... SYSTEM>>> block")
    system = m.group(1).strip()
    examples = re.findall(r"<<<EXAMPLE\n(.*?)\nEXAMPLE>>>", text, re.S)
    if examples:
        system += "\n\nExamples:\n\n" + "\n\n".join(e.strip() for e in examples)
    return system, hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(args):
    cfg = {"backend": "ollama", "model": None, "think": False, "seed": 20261023, "temperature": 0,
           "num_ctx": 4096, "parallel": 4}
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, encoding="utf-8") as f:
            cfg.update(json.load(f))
    if getattr(args, "model", None):
        cfg["model"] = args.model
    if getattr(args, "backend", None):
        cfg["backend"] = args.backend
    if getattr(args, "parallel", None):
        cfg["parallel"] = args.parallel
    if not cfg["model"]:
        sys.exit("No annotator model pinned: set \"model\" in eval/annotator.json or pass --model.")
    return cfg


def ollama_info(model):
    try:
        r = requests.post(f"{OLLAMA_URL}/api/show", json={"model": model}, timeout=30)
        r.raise_for_status()
        d = r.json()
        det = d.get("details", {})
        digest = hashlib.sha256(json.dumps(d.get("model_info", {}), sort_keys=True).encode()).hexdigest()[:16]
        return {"family": det.get("family"), "parameter_size": det.get("parameter_size"),
                "quantization_level": det.get("quantization_level"), "modified_at": d.get("modified_at"),
                "digest": digest}
    except Exception as e:
        sys.exit(f"ollama: cannot read model {model!r} ({e.__class__.__name__}: {e}). Is Ollama running and the model pulled?")


def model_id(cfg):
    if cfg["backend"] == "ollama":
        info = ollama_info(cfg["model"])
        return (f"ollama:{cfg['model']}@{info['digest']}|think={cfg['think']}|seed={cfg['seed']}"
                f"|temp={cfg['temperature']}|ctx={cfg['num_ctx']}"), info
    return f"anthropic:{cfg['model']}", {}


def user_message(pass_no, it, side=""):
    msg = f"Provision A:\n{it['text_a']}\n\nProvision B:\n{it['text_b']}"
    if pass_no == 2:
        msg += f"\n\nNarrower side: {side}"
    return msg


def query_ollama(cfg, system, pass_no, it, side):
    body = {
        "model": cfg["model"], "stream": False, "think": bool(cfg["think"]), "format": SCHEMAS[pass_no],
        "options": {"temperature": cfg["temperature"], "seed": cfg["seed"], "num_ctx": cfg["num_ctx"], "top_k": 1},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_message(pass_no, it, side)}],
    }
    t0 = time.time()
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=900)
    r.raise_for_status()
    d = r.json()
    usage = {"prompt_eval_count": d.get("prompt_eval_count"), "eval_count": d.get("eval_count"),
             "total_duration_s": round(d.get("total_duration", 0) / 1e9, 3), "wall_s": round(time.time() - t0, 3)}
    return d["message"]["content"], usage, d.get("done_reason")


def query_anthropic(cfg, system, pass_no, it, side):
    import anthropic
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=cfg["model"], max_tokens=1024, system=system,
        messages=[{"role": "user", "content": user_message(pass_no, it, side)}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMAS[pass_no]}},
    )
    if resp.stop_reason == "refusal":
        return None, {"request_id": resp._request_id}, "refusal"
    text = next((b.text for b in resp.content if b.type == "text"), "")
    return text, {"request_id": resp._request_id, "input_tokens": resp.usage.input_tokens,
                  "output_tokens": resp.usage.output_tokens}, resp.stop_reason


def text_sha(it):
    """Hash of the two texts, so a regenerated item (same id, new text) is never served from the cache."""
    sep = chr(10) + chr(31) + chr(10)
    return hashlib.sha256((it["text_a"] + sep + it["text_b"]).encode("utf-8")).hexdigest()


def cache_key(pass_no, item_id, mid, prompt_sha, tsha):
    return (pass_no, item_id, mid, prompt_sha, tsha)


def query(cfg, mid, pass_no, system, prompt_sha, it, side=""):
    rec = {"pass": pass_no, "item_id": it["item_id"], "model": mid, "backend": cfg["backend"], "model_tag": cfg["model"],
           "think": cfg["think"], "seed": cfg["seed"], "temperature": cfg["temperature"], "num_ctx": cfg["num_ctx"],
           "parallel": cfg["parallel"], "prompt_sha256": prompt_sha, "text_sha256": text_sha(it),
           "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "raw": None, "parsed": None, "usage": None, "stop": None, "error": None}
    try:
        fn = query_ollama if cfg["backend"] == "ollama" else query_anthropic
        text, usage, stop = fn(cfg, system, pass_no, it, side)
        rec["usage"], rec["stop"] = usage, stop
        if text is None:
            rec["error"] = "refusal"
        else:
            rec["raw"] = text
            data = json.loads(text)
            if pass_no == 1:
                name, s = parse_label(data["label"], data.get("narrower_side", ""))
                rec["parsed"] = {"label": name, "narrower_side": s}
            else:
                rec["parsed"] = {"question": data["question"], "answer_key": data["answer_key"]}
    except Exception as e:  # network, JSON, schema, API errors: recorded, item left unlabeled
        rec["error"] = f"{e.__class__.__name__}: {e}"[:500]
    return rec


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("parsed"):
                    cache[cache_key(rec.get("pass", 1), rec["item_id"], rec["model"], rec["prompt_sha256"],
                                    rec.get("text_sha256", ""))] = rec
    return cache


def run_pass(cfg, mid, pass_no, items, cache, cache_f, sides=None, progress=True):
    """Run one pass over items with a thread pool; returns {item_id: rec}. Writes new records to cache_f."""
    system, prompt_sha = load_prompt(pass_no)
    sides = sides or {}
    results, todo = {}, []
    for it in items:
        k = cache_key(pass_no, it["item_id"], mid, prompt_sha, text_sha(it))
        if k in cache:
            results[it["item_id"]] = cache[k]
        else:
            todo.append(it)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=cfg["parallel"]) as pool:
        futs = [pool.submit(query, cfg, mid, pass_no, system, prompt_sha, it, sides.get(it["item_id"], "")) for it in todo]
        for fut in futs:
            rec = fut.result()
            results[rec["item_id"]] = rec
            if cache_f is not None:
                cache_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_f.flush()
                if rec.get("parsed"):
                    cache[cache_key(pass_no, rec["item_id"], mid, prompt_sha, rec["text_sha256"])] = rec
            done += 1
            if progress and done % 500 == 0:
                print(f"  pass {pass_no}: {done}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return results, len(todo), time.time() - t0


def cmd_timing(args):
    """Runtime estimate only. Nothing is written and no label is printed."""
    cfg = load_config(args)
    if getattr(args, "think", False):
        cfg["think"] = True
    mid, info = model_id(cfg)
    items = read_csv(args.items)
    if args.limit:
        items = items[: args.limit]
    system1, sha1 = load_prompt(1)
    query(cfg, mid, 1, system1, sha1, items[0])                     # warm-up (model load), not timed
    r1, n1, t1 = run_pass(cfg, mid, 1, items, {}, None, progress=False)
    exc = {i: r["parsed"]["narrower_side"] for i, r in r1.items() if r.get("parsed") and r["parsed"]["label"] == "Exception"}
    items2 = [it for it in items if it["item_id"] in exc]
    r2, n2, t2 = run_pass(cfg, mid, 2, items2, {}, None, sides=exc, progress=False) if items2 else ({}, 0, 0.0)
    fail1 = sum(1 for r in r1.values() if not r.get("parsed"))
    fail2 = sum(1 for r in r2.values() if not r.get("parsed"))
    out1 = [r["usage"]["eval_count"] for r in r1.values() if r.get("usage") and r["usage"].get("eval_count")]
    out2 = [r["usage"]["eval_count"] for r in r2.values() if r.get("usage") and r["usage"].get("eval_count")]
    per1 = t1 / n1 if n1 else float("nan")
    per2 = t2 / n2 if n2 else float("nan")
    print(f"model: {mid}  ({info.get('parameter_size')}, {info.get('quantization_level')}) think={cfg['think']} "
          f"parallel={cfg['parallel']} num_ctx={cfg['num_ctx']}")
    print(f"pass 1: {n1} items in {t1:.1f} s = {per1:.2f} s/item wall (parallel), mean output tokens "
          f"{sum(out1) / len(out1) if out1 else float('nan'):.0f}, failures {fail1}")
    # the number of pass-2 items equals the number of Exception labels in the discarded run, so it is not printed
    print(f"pass 2: {per2:.2f} s/item wall (parallel) on the pass-1 Exception pairs, mean output tokens "
          f"{sum(out2) / len(out2) if out2 else float('nan'):.0f}, failures {fail2}")
    for n in (50629, 69493):
        p1 = n * per1 / 3600
        line = f"  {n:>6} candidates: pass 1 ~{p1:.1f} h"
        if n2:
            line += "; pass 2 at 10/25/50% Exception: " + ", ".join(f"~{n * s * per2 / 3600:.1f} h" for s in (0.10, 0.25, 0.50))
        print(line)
    print("outputs discarded; nothing written")


def cmd_run(args):
    cfg = load_config(args)
    if cfg["backend"] == "anthropic" and not args.approved:
        sys.exit("The anthropic backend is the pre-registered fallback only; pass --approved after Steven's go-ahead.")
    mid, info = model_id(cfg)
    items = read_csv(args.items)
    if args.limit:
        items = items[: args.limit]
    cache = load_cache(CACHE_FILE)
    os.makedirs(CACHE_DIR, exist_ok=True)
    t0 = time.time()
    with open(CACHE_FILE, "a", encoding="utf-8") as cache_f:
        r1, n1, t1 = run_pass(cfg, mid, 1, items, cache, cache_f)
        exc = {i: r["parsed"]["narrower_side"] for i, r in r1.items() if r.get("parsed") and r["parsed"]["label"] == "Exception"}
        items2 = [it for it in items if it["item_id"] in exc]
        r2, n2, t2 = run_pass(cfg, mid, 2, items2, cache, cache_f, sides=exc) if items2 else ({}, 0, 0.0)
    labels, failures = [], []
    for it in items:
        r = r1.get(it["item_id"])
        if not r or not r.get("parsed"):
            failures.append((it["item_id"], (r or {}).get("error")))
            continue
        row = {"item_id": it["item_id"], **r["parsed"], "note": "", "question": "", "answer_key": ""}
        q = r2.get(it["item_id"])
        if q and q.get("parsed"):
            row.update(q["parsed"])
        elif it["item_id"] in exc:
            failures.append((it["item_id"], "pass 2: " + str((q or {}).get("error"))))
        labels.append(row)
    out = os.path.join(CACHE_DIR, f"ai_labels_{args.tag}.csv")
    write_csv(out, labels, LABEL_COLUMNS)
    print(f"model={mid}\nparallel={cfg['parallel']} items={len(items)} pass1 new={n1} pass2 new={n2} "
          f"labeled={len(labels)} failed={len(failures)}  {(time.time() - t0) / 60:.1f} min")
    for i, err in failures[:20]:
        print(f"  {i}: {err}")
    print(f"wrote {os.path.relpath(out, ROOT)}")


def cmd_selfcheck(args):
    cfg = load_config(args)
    mid, info = model_id(cfg)
    system, prompt_sha = load_prompt(1)
    items = read_csv(args.items)
    frozen = load_cache(CACHE_FILE)
    labeled = [it for it in items if cache_key(1, it["item_id"], mid, prompt_sha, text_sha(it)) in frozen]
    rng = random.Random(args.seed)
    n = max(1, round(args.fraction * len(labeled)))
    sample = rng.sample(sorted(labeled, key=lambda r: r["item_id"]), min(n, len(labeled)))
    second = load_cache(SELFCHECK_FILE)
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(SELFCHECK_FILE, "a", encoding="utf-8") as f:
        run_pass(cfg, mid, 1, sample, second, f, progress=False)
    a, b, ids = [], [], []
    for it in sample:
        k = cache_key(1, it["item_id"], mid, prompt_sha, text_sha(it))
        if k in second:
            pa, pb = frozen[k]["parsed"], second[k]["parsed"]
            a.append(key(pa["label"], pa["narrower_side"]))
            b.append(key(pb["label"], pb["narrower_side"]))
            ids.append(it["item_id"])
    kappa, n_, po = cohen_kappa(a, b)
    report = {"model": mid, "prompt_sha256": prompt_sha, "seed": args.seed, "fraction": args.fraction,
              "parallel": cfg["parallel"], "server_OLLAMA_NUM_PARALLEL": os.environ.get("OLLAMA_NUM_PARALLEL"),
              "note": "Both runs used the same greedy settings; any disagreement below is nondeterminism, "
                      "possibly from batched parallel decoding, since nothing else varies.",
              "n_sampled": len(sample), "n_compared": n_, "observed_agreement": po, "kappa": kappa,
              "disagreements": [i for i, x, y in zip(ids, a, b) if x != y]}
    out = os.path.join(CACHE_DIR, f"selfcheck_{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"self-consistency (parallel={cfg['parallel']}): n={n_} observed agreement={po:.3f} kappa={kappa:.3f}; "
          f"disagreements: {', '.join(report['disagreements']) or '-'}")
    print(f"wrote {os.path.relpath(out, ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("timing", "run", "selfcheck"):
        p = sub.add_parser(name)
        p.add_argument("--items", required=True)
        p.add_argument("--model", help="override the pinned model tag (recorded in the cache key)")
        p.add_argument("--backend", choices=["ollama", "anthropic"])
        p.add_argument("--parallel", type=int, help="worker threads; match the server's OLLAMA_NUM_PARALLEL")
        p.add_argument("--limit", type=int)
        if name != "timing":
            p.add_argument("--tag", required=True)
        else:
            p.add_argument("--think", action="store_true", help="time with thinking on (for the record only)")
        if name == "run":
            p.add_argument("--approved", action="store_true", help="required for the anthropic fallback backend")
        if name == "selfcheck":
            p.add_argument("--fraction", type=float, default=0.10)
            p.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    {"timing": cmd_timing, "run": cmd_run, "selfcheck": cmd_selfcheck}[args.cmd](args)


if __name__ == "__main__":
    main()
