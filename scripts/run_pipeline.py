#!/usr/bin/env python
"""The experiment, end to end, for one split (pre-registration sections 4 and 5).

    python scripts/run_pipeline.py --split dev --items qwen     debugging: the annotator's dev labels and questions
    python scripts/run_pipeline.py --split dev --items fable    dev pairs the reference labeler confirmed
    python scripts/run_pipeline.py --split test --items fable --test-run   the single test run (after the freeze)

Stages, in order, each timed:
    items       exception items (rule, exception, question, answer key) and contradiction pairs
    retrieve    all-MiniLM-L6-v2, top 10; corpus = current chunks (one per distinct text) plus every
                chunk of an item that is not a current chunk (the older or synthetic side of a
                contradiction pair); ranked ids cached in the run folder and reused
    c1          cross-encoder/nli-deberta-v3-large on every pair of passages in a top 10, both orders;
                a pair is flagged when contradiction is the top label in either order
    filter      C0 keeps everything. C1 visits pairs (i, j), i ranked above j, in rank order, and drops
                j when the pair is flagged and both are still present. C2 does the same but keeps both
                (a veto) when one passage's extracted condition set is a proper subset of the other's
    c2          Gemma 4 12B extracts each passage's conditions (closed vocabulary, one passage at a time)
    generate    Llama 3.1 8B Instruct answers each question from the passages each condition kept
    score       the FINAL line against the answer key; undecided answers go to a blind grading batch
    metrics     P1 to P4, the random-veto control (1,000 seeds), breakdowns

Guards: every item must belong to the requested split. The test split runs only with --test-run
and only when eval/keys/FREEZE exists. `--items qwen` is for dev only.

Caches (eval/cache/pipeline/, keyed by model, prompt hash and text, shared by all runs):
    nli_<model>.jsonl, c2_extract.jsonl, answers.jsonl
Run folder: data/results/pipeline/<split>_<items>[_<tag>]/
    corpus.jsonl, retrieval.json, items.csv, filter.csv, answers.csv, grading_batch.csv,
    grading_key.csv, report.json
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "data"))
from labeling import read_csv, read_labels, write_csv  # noqa: E402

EVAL = os.path.join(ROOT, "eval")
KEYS_DIR = os.path.join(EVAL, "keys")
CACHE_DIR = os.path.join(EVAL, "cache", "pipeline")
FABLE_DIR = os.path.join(EVAL, "cache", "claude_validation")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11435")   # the one-request-at-a-time server (see below)
SEED = 20261023
TOP_K = 10
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_PRIMARY = "cross-encoder/nli-deberta-v3-large"
EXTRACT_MODEL = "gemma4:12b-it-q4_K_M"
ANSWER_MODEL = "llama3.1:8b-instruct-q4_K_M"
CONDITIONS = ("C0", "C1", "C2")
N_RANDOM = 1000
# Ollama settings (4.3, 4.4). The server is started with OLLAMA_NUM_PARALLEL=1 and OLLAMA_MAX_LOADED_MODELS=1:
#     OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
# and this script sends one request at a time. num_ctx = longest prompt measured on dev + 512 tokens
# (extraction 2,108 + 512; generation 932 + 512). All layers on the GPU (num_gpu 999).
EXTRACT_NUM_CTX = 2620
ANSWER_NUM_CTX = 1444
NUM_GPU = 999
RELOAD_EVERY = 100   # unload and reload the model after this many new requests
N_BOOT = 10000
# Fable label files per split (copied into eval/cache/claude_validation/ when they exist).
FABLE_FILES = {"dev": ["batch_dev_labels.csv", "batch_dev_2_labels.csv"],
               "test": ["labels.csv", "batch_test_1_labels.csv", "batch_test_2_labels.csv", "batch_synth_labels.csv"]}


# --------------------------------------------------------------------------- small helpers

def sha(*parts):
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def norm(text):
    return " ".join(text.split())


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class JsonlCache:
    """Append-only key -> record cache."""

    def __init__(self, name):
        os.makedirs(CACHE_DIR, exist_ok=True)
        self.path = os.path.join(CACHE_DIR, name)
        self.data = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    self.data[rec["key"]] = rec
        self.f = open(self.path, "a", encoding="utf-8")

    def get(self, key):
        return self.data.get(key)

    def put(self, key, rec):
        rec = {"key": key, **rec}
        self.data[key] = rec
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()
        return rec


PROMPT_TOKENS = defaultdict(int)   # model -> longest prompt seen in this run


def ollama_chat(model, system, user, num_ctx, schema=None, num_predict=None):
    body = {"model": model, "stream": False,
            "options": {"temperature": 0, "top_k": 1, "seed": SEED, "num_ctx": num_ctx, "num_gpu": NUM_GPU},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if schema is not None:
        body["format"] = schema
    if num_predict:
        body["options"]["num_predict"] = num_predict
    if model.startswith("gemma"):
        body["think"] = False
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=900)
    r.raise_for_status()
    d = r.json()
    used = d.get("prompt_eval_count", 0) + d.get("eval_count", 0)
    PROMPT_TOKENS[model] = max(PROMPT_TOKENS[model], d.get("prompt_eval_count", 0))
    if used >= num_ctx - 4:
        raise RuntimeError(f"context overflow: {used} tokens with num_ctx {num_ctx}")
    return d["message"]["content"]


def ollama_info():
    out = {"version": requests.get(f"{OLLAMA_URL}/api/version", timeout=30).json().get("version")}
    tags = {m["name"]: m["digest"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=30).json()["models"]}
    for m in (EXTRACT_MODEL, ANSWER_MODEL):
        if m not in tags:
            sys.exit(f"Ollama model {m} is not installed")
        out[m] = tags[m]
    return out


def ollama_loaded():
    try:
        return [m["name"] for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=30).json().get("models", [])]
    except requests.RequestException:
        return []


LOADED = {}   # model -> what Ollama reported right after loading it


def ollama_ps(model):
    try:
        for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=30).json().get("models", []):
            if m["name"] == model:
                return {"size_bytes": m.get("size"), "size_vram_bytes": m.get("size_vram"), "context_length": m.get("context_length"),
                        "fully_on_gpu": m.get("size") == m.get("size_vram")}
    except requests.RequestException:
        pass
    return None


def ollama_unload(keep=None):
    """Unload every Ollama model except `keep` (a keep_alive 0 request), so two models are never loaded together."""
    for _ in range(3):
        names = [n for n in ollama_loaded() if n != keep]
        if not names:
            return
        for n in names:
            try:
                requests.post(f"{OLLAMA_URL}/api/generate", json={"model": n, "keep_alive": 0}, timeout=120)
            except requests.RequestException:
                pass
        time.sleep(2)
    left = [n for n in ollama_loaded() if n != keep]
    if left:
        sys.exit(f"STOPPED: could not unload Ollama models {left}")


def free_torch():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


MEMLOG = []
MIN_FREE_GB = 3.0   # stop, rather than retry, when available system memory falls below this


def mem_check(stage, log=True):
    """Record memory use at a stage; stop the run if the machine is short of memory."""
    import subprocess
    import psutil
    vm = psutil.virtual_memory()
    rec = {"stage": stage, "ram_available_gb": round(vm.available / 2 ** 30, 2), "ram_used_gb": round(vm.used / 2 ** 30, 2),
           "process_rss_gb": round(psutil.Process().memory_info().rss / 2 ** 30, 2)}
    if log or rec["ram_available_gb"] < MIN_FREE_GB:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            rec["gpu_used_mib"] = int(out.splitlines()[0])
        except Exception:
            rec["gpu_used_mib"] = None
        rec["ollama_loaded"] = ollama_loaded()
        MEMLOG.append(rec)
        print(f"  memory [{stage}]: {rec}", flush=True)
    if rec["ram_available_gb"] < MIN_FREE_GB:
        sys.exit(f"STOPPED for low memory at stage '{stage}': {rec['ram_available_gb']} GB of system memory available "
                 f"(limit {MIN_FREE_GB}); this process uses {rec['process_rss_gb']} GB, GPU {rec.get('gpu_used_mib')} MiB, "
                 f"Ollama has {rec.get('ollama_loaded')} loaded. Finished work is cached; nothing was retried.")
    return rec


def clopper_pearson(k, n):
    import nli_premise_check as nli
    return nli.clopper_pearson(k, n) if n else (float("nan"), float("nan"))


def rate(k, n):
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)] if n else None}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adj, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adj[i] = running
    return adj


# --------------------------------------------------------------------------- items

def batch_strata(split):
    """{item_id: screener's label} for every pair of this split sent to the reference labeler."""
    out = {}
    for name in ("reference_batches.csv", "reference_batches_dev2.csv"):
        path = os.path.join(KEYS_DIR, name)
        if os.path.exists(path):
            out.update({r["item_id"]: r["stratum"] for r in read_csv(path) if r["split"] == split})
    return out


def org_of(stratum):
    return stratum.split("/")[0]


def load_items(split, source):
    split_rows = {r["item_id"]: r for r in read_csv(os.path.join(KEYS_DIR, "split.csv"))}
    cands = {}
    with open(os.path.join(KEYS_DIR, "candidates.csv"), newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if split_rows[r["item_id"]]["split"] == split:   # rows of the other split are never kept
                cands[r["item_id"]] = r
    qwen = {r["item_id"]: r for r in read_csv(os.path.join(EVAL, "cache", f"ai_labels_{split}.csv"))}

    chosen = []   # (item_id, type, narrower side, synthetic row or None)
    if source == "qwen":
        if split != "dev":
            sys.exit("--items qwen is a debugging source and runs on dev only")
        for i, r in sorted(qwen.items()):
            if r["label"] == "Exception":
                chosen.append((i, "exception", r["narrower_side"], None))
            elif r["label"] == "Contradiction":
                chosen.append((i, "contradiction", "", None))
    elif split == "test":
        # the final test eval set (scripts/assemble_test_set.py, then scripts/finalize_test_set.py):
        # exception items that passed the blind key check, found contradictions, and the synthetic
        # contradictions the reference labeler confirmed
        syn = {r["item_id"]: r for r in read_csv(os.path.join(KEYS_DIR, "synthetic_contradictions.csv"))}
        items = []
        for r in read_csv(os.path.join(KEYS_DIR, "test_eval_set_final.csv")):
            i = r["item_id"]
            if r["source"] == "synthetic":
                y = syn[i]
                ta, tb = (y["text_rewrite"], y["text_original"]) if y["rewrite_side"] == "A" else (y["text_original"], y["text_rewrite"])
                items.append({"item_id": i, "type": "contradiction", "org": r["org"], "kind": "synthetic",
                              "text_a": ta, "text_b": tb, "narrower": "", "question": "", "answer_key": ""})
                continue
            if split_rows[i]["split"] != "test":
                sys.exit(f"REFUSED: {i} is not a test item")
            c = cands[i]
            it = {"item_id": i, "type": r["type"], "org": r["org"], "kind": c["candidate_kind"],
                  "text_a": c["text_a"], "text_b": c["text_b"], "narrower": r["narrower"], "question": "", "answer_key": ""}
            if r["type"] == "exception":
                if r["narrower"] not in ("A", "B") or not r["question"] or not r["answer_key"]:
                    sys.exit(f"{i}: exception item without a narrower side, question or answer key")
                it["exception_text"] = c["text_a"] if r["narrower"] == "A" else c["text_b"]
                it["rule_text"] = c["text_b"] if r["narrower"] == "A" else c["text_a"]
                it["question"], it["answer_key"] = r["question"], r["answer_key"]
            items.append(it)
        return items
    else:
        strata = batch_strata(split)
        if split == "test":
            for r in read_csv(os.path.join(KEYS_DIR, "validation_sample.csv")):
                if r["stratum"] in ("Exception", "Contradiction"):
                    strata[r["item_id"]] = r["stratum"]
        synthetic = {}
        syn_path = os.path.join(KEYS_DIR, "synthetic_contradictions.csv")
        if split == "test" and os.path.exists(syn_path):
            synthetic = {r["item_id"]: r for r in read_csv(syn_path)}
        fable, found = {}, []
        for name in FABLE_FILES[split]:
            path = os.path.join(FABLE_DIR, name)
            if not os.path.exists(path):
                continue
            found.append(name)
            for r in read_csv(path):
                side = (r.get("narrower_side") or "").strip()
                fable[r["pair_id"]] = (r["label"].strip(), "" if side.lower() == "none" else side.upper())
        if not found:
            sys.exit(f"no reference labels for {split} in {os.path.relpath(FABLE_DIR, ROOT)} (expected {FABLE_FILES[split]})")
        print(f"reference label files: {found}; {len(fable)} labeled pairs")
        n_syn, shortfall = 0, None
        real_contra = sum(1 for i, (lab, _) in fable.items() if i in strata and strata[i] == lab == "Contradiction")
        if synthetic:
            shortfall = max(0, 30 - real_contra)
        for i, (lab, side) in sorted(fable.items()):
            if i in synthetic:
                continue
            if i not in strata:
                sys.exit(f"{i}: labeled pair is not a screened {split} candidate")
            if lab != strata[i]:        # the reference labeler did not confirm the screener's label
                continue
            chosen.append((i, lab.lower(), side, None))
        for i, r in sorted(synthetic.items(), key=lambda kv: int(kv[1]["position"])):
            if fable.get(i, ("", ""))[0] == "Contradiction" and n_syn < shortfall:   # first `shortfall` confirmed, in seeded order
                chosen.append((i, "contradiction", "", r))
                n_syn += 1

    items = []
    for i, typ, side, syn in chosen:
        if syn is not None:
            a, b = (syn["text_rewrite"], syn["text_original"]) if syn["rewrite_side"] == "A" else (syn["text_original"], syn["text_rewrite"])
            items.append({"item_id": i, "type": typ, "org": "walmart" if syn["doc"].startswith("walmart") else "bobs",
                          "kind": "synthetic", "text_a": a, "text_b": b, "narrower": "", "question": "", "answer_key": ""})
            continue
        if split_rows[i]["split"] != split:
            sys.exit(f"REFUSED: {i} is not a {split} item")
        c = cands[i]
        it = {"item_id": i, "type": typ, "org": org_of(split_rows[i]["stratum"]), "kind": c["candidate_kind"],
              "text_a": c["text_a"], "text_b": c["text_b"], "narrower": side, "question": "", "answer_key": ""}
        if typ == "exception":
            if side not in ("A", "B"):
                sys.exit(f"{i}: exception item without a narrower side")
            it["exception_text"] = c["text_a"] if side == "A" else c["text_b"]
            it["rule_text"] = c["text_b"] if side == "A" else c["text_a"]
            it["question"], it["answer_key"] = qwen[i]["question"], qwen[i]["answer_key"]
            if not it["question"] or not it["answer_key"]:
                sys.exit(f"{i}: exception item without a question or answer key")
        items.append(it)
    return items


def fable_confirmed_dev():
    """{item_id: label} for dev candidates whose reference label equals the screener's label."""
    strata, out = batch_strata("dev"), {}
    for name in FABLE_FILES["dev"]:
        path = os.path.join(FABLE_DIR, name)
        if os.path.exists(path):
            out.update({r["pair_id"]: r["label"].strip() for r in read_csv(path)
                        if r["pair_id"] in strata and r["label"].strip() == strata[r["pair_id"]]})
    return out


def pilot_contradictions():
    """C01 to C06: the hand-built synthetic contradictions of the pilot (dev-side check of C2's veto only).
    Scored at pair level; they are not added to the retrieval corpus."""
    out = []
    with open(os.path.join(ROOT, "data", "premise_pairs_verbatim.csv"), newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["pair_id"] in ("C01", "C02", "C03", "C04", "C05", "C06"):
                if r["pair_type"] != "contradiction_synthetic":
                    sys.exit(f"{r['pair_id']}: not a synthetic contradiction")
                org = "walmart" if r["doc"].startswith("walmart") else "bobs" if r["doc"].startswith("bobs") else r["doc"]
                out.append({"item_id": "pilot-" + r["pair_id"], "type": "contradiction", "org": org, "kind": "pilot_synthetic",
                            "source": "pilot_synthetic", "text_a": r["a_verbatim"], "text_b": r["b_verbatim"],
                            "narrower": "", "question": "", "answer_key": ""})
    if len(out) != 6:
        sys.exit("expected C01 to C06 in data/premise_pairs_verbatim.csv")
    return out


# --------------------------------------------------------------------------- retrieval

def build_corpus(items):
    corpus, index = [], {}
    with open(os.path.join(ROOT, "data", "corpus", "chunks.jsonl"), encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            t = norm(c["chunk_text"])
            if t not in index:
                index[t] = len(corpus)
                corpus.append({"id": c["id"], "text": c["chunk_text"], "source": "current"})
    n_current = len(corpus)
    for it in items:
        if it["kind"] == "pilot_synthetic":
            continue
        for t in (it["text_a"], it["text_b"]):
            if norm(t) not in index:
                index[norm(t)] = len(corpus)
                corpus.append({"id": "extra:" + sha(norm(t))[:12], "text": t, "source": f"{it['type']} item"})
    return corpus, index, n_current


def retrieve(items, corpus, out_dir):
    path = os.path.join(out_dir, "retrieval.json")
    corpus_sha = sha(*[c["id"] + "|" + c["text"] for c in corpus])
    questions = {it["item_id"]: it["question"] for it in items if it["type"] == "exception"}
    if os.path.exists(path):
        saved = json.load(open(path, encoding="utf-8"))
        if saved["corpus_sha256"] == corpus_sha and saved["questions_sha256"] == sha(*sorted(f"{k}|{v}" for k, v in questions.items())):
            return saved["ranked"], True
        sys.exit(f"{os.path.relpath(path, ROOT)} was made for a different corpus or item set; use a new --tag")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([c["text"] for c in corpus], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    ids = sorted(questions)
    q = model.encode([questions[i] for i in ids], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    sims = q @ emb.T
    ranked = {}
    for row, i in enumerate(ids):
        order = sorted(range(len(corpus)), key=lambda j: (-float(sims[row][j]), j))[:TOP_K]
        ranked[i] = order
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model": EMBED_MODEL, "k": TOP_K, "corpus_sha256": corpus_sha,
                   "questions_sha256": sha(*sorted(f"{k}|{v}" for k, v in questions.items())), "ranked": ranked}, f)
    del model, emb, q, sims
    free_torch()
    return ranked, False


# --------------------------------------------------------------------------- C1

def nli_flags(pairs, model_name, batch_size=32):
    """pairs: set of (text_x, text_y) unordered. Returns {frozenset pair: flagged}, and counts."""
    cache = JsonlCache("nli_" + re.sub(r"[^A-Za-z0-9]+", "_", model_name) + ".jsonl")
    directed = []
    for x, y in pairs:
        directed += [(x, y), (y, x)]
    todo = [d for d in directed if cache.get(sha(model_name, d[0], d[1])) is None]
    revision = None
    if todo:
        import nli_premise_check as nli
        ollama_unload()
        mem_check("c1 before loading the NLI model")
        clf = nli.HFClassifier(model_name, "auto", 512)
        revision = clf.revision
        step = 4000
        for s in range(0, len(todo), step):
            part = todo[s:s + step]
            probs = clf.predict([p for p, _ in part], [h for _, h in part], batch_size)
            for (p, h), pr in zip(part, probs):
                cache.put(sha(model_name, p, h), {"argmax": max(pr, key=pr.get), "p_con": round(pr["contradiction"], 4)})
            print(f"  nli {min(s + step, len(todo))}/{len(todo)}", flush=True)
            mem_check("c1 NLI scoring", log=(s == 0))
        del clf
        free_torch()
    flags = {}
    for x, y in pairs:
        f = any(cache.get(sha(model_name, p, h))["argmax"] == "contradiction" for p, h in ((x, y), (y, x)))
        flags[frozenset((x, y))] = f
    return flags, len(todo), revision


def hf_revision(model_name):
    """Commit hash of the locally cached snapshot of a Hugging Face model."""
    snap = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                        "models--" + model_name.replace("/", "--"), "snapshots")
    revs = sorted(os.listdir(snap)) if os.path.isdir(snap) else []
    return revs[0] if len(revs) == 1 else (revs or None)


# --------------------------------------------------------------------------- C2

def load_extractor():
    vocab = json.load(open(os.path.join(EVAL, "c2_vocabulary.json"), encoding="utf-8"))
    prompt = read_text(os.path.join(EVAL, "c2_extraction_prompt.md"))
    keys = vocab["keys"]
    schema = {"type": "object", "required": keys,
              "properties": {k: {"type": "array", "items": {"type": "string", "enum": vocab["values"][k]}} for k in keys}}
    return {"prompt": prompt, "prompt_sha": sha(prompt), "vocab_sha": sha(json.dumps(vocab, sort_keys=True)),
            "schema": schema, "keys": keys, "values": vocab["values"]}


def extract_conditions(texts, ex, parallel):
    """{text: frozenset of (key, value)} or None when the extraction failed."""
    cache = JsonlCache("c2_extract.jsonl")

    def key_of(t):
        return sha(EXTRACT_MODEL, ex["prompt_sha"], ex["vocab_sha"], t)

    def one(t):
        rec = {"model": EXTRACT_MODEL, "prompt_sha256": ex["prompt_sha"], "text": t, "raw": None, "conditions": None, "error": None}
        try:
            rec["raw"] = ollama_chat(EXTRACT_MODEL, ex["prompt"], f"Provision:\n{t}\nAnswer:", EXTRACT_NUM_CTX, schema=ex["schema"])
            data = json.loads(rec["raw"])
            conds = sorted({(k, v) for k in ex["keys"] for v in data.get(k, []) if v in ex["values"][k]})
            rec["conditions"] = [list(c) for c in conds]
        except Exception as e:
            rec["error"] = f"{e.__class__.__name__}: {e}"[:300]
        return t, rec

    todo = sorted(t for t in texts if cache.get(key_of(t)) is None)
    if todo:
        ollama_unload(keep=EXTRACT_MODEL)
    for n, t in enumerate(todo, start=1):          # one request at a time
        cache.put(key_of(t), one(t)[1])
        if n == 1:
            LOADED[EXTRACT_MODEL] = ollama_ps(EXTRACT_MODEL)
        if n % 10 == 0 or n == 1:
            mem_check("c2 extraction (Gemma loaded)", log=(n == 1 or n % RELOAD_EVERY == 0))
        if n % RELOAD_EVERY == 0:
            ollama_unload()
            print(f"  extract {n}/{len(todo)} (Gemma unloaded, reloading)", flush=True)
    ollama_unload()
    out = {}
    for t in texts:
        rec = cache.get(key_of(t))
        out[t] = None if rec["conditions"] is None else frozenset(tuple(c) for c in rec["conditions"])
    return out, len(todo)


VETO_RULE = "containment"   # "differ" is an exploratory variant (an unlogged deviation; not eligible for selection)
HIERARCHY = False            # frozen: revision 1 (no is-a table). True = revision 2: add every broader item category (eval/c2_is_a.json) before comparing
_IS_A = None


def expand(conds):
    """Add every broader category of each item_category value (transitively)."""
    global _IS_A
    if conds is None or not HIERARCHY:
        return conds
    if _IS_A is None:
        _IS_A = {c: v["broader"] for c, v in json.load(open(os.path.join(EVAL, "c2_is_a.json"), encoding="utf-8"))["is_a"].items()}
    out = set(conds)
    for k, v in conds:
        while k == "item_category" and v in _IS_A:
            v = _IS_A[v]
            out.add((k, v))
    return frozenset(out)


def is_veto(cx, cy):
    """differ: the two passages state different scopes (their condition sets are not identical).
    containment: one condition set is a proper subset of the other.
    A failed extraction never vetoes."""
    if cx is None or cy is None:
        return False
    cx, cy = expand(cx), expand(cy)
    if VETO_RULE == "differ":
        return cx != cy
    return cx < cy or cy < cx


# --------------------------------------------------------------------------- filter

def run_filter(texts, flags, veto):
    """Visit (i, j), i ranked above j, in rank order. Returns the kept mask and the flagged visits."""
    present = [True] * len(texts)
    visits = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if present[i] and present[j] and flags[frozenset((texts[i], texts[j]))]:
                v = bool(veto and veto(texts[i], texts[j]))
                visits.append((i, j, v))
                if not v:
                    present[j] = False
    return present, visits


# --------------------------------------------------------------------------- generation and scoring

def generate_answers(jobs, parallel):
    """jobs: {(question, tuple of passages)}. Returns {(question, passages): answer text}."""
    system = read_text(os.path.join(EVAL, "answer_prompt.md"))
    psha = sha(system)
    cache = JsonlCache("answers.jsonl")

    def key_of(job):
        return sha(ANSWER_MODEL, psha, job[0], *job[1])

    def one(job):
        q, passages = job
        user = "Passages:\n" + "\n".join(f"[{n}] {p}" for n, p in enumerate(passages, start=1)) + f"\n\nQuestion: {q}"
        if not passages:
            user = f"Passages:\n(none)\n\nQuestion: {q}"
        try:
            return job, {"model": ANSWER_MODEL, "prompt_sha256": psha, "answer": ollama_chat(ANSWER_MODEL, system, user, ANSWER_NUM_CTX, num_predict=400), "error": None}
        except Exception as e:
            return job, {"model": ANSWER_MODEL, "prompt_sha256": psha, "answer": None, "error": f"{e.__class__.__name__}: {e}"[:300]}

    todo = sorted(j for j in jobs if cache.get(key_of(j)) is None)
    if todo:
        ollama_unload(keep=ANSWER_MODEL)
    for n, job in enumerate(todo, start=1):        # one request at a time
        rec = one(job)[1]
        if rec["error"] is None:
            cache.put(key_of(job), rec)
        else:
            print(f"  generation error: {rec['error']}", flush=True)
        if n == 1:
            LOADED[ANSWER_MODEL] = ollama_ps(ANSWER_MODEL)
        if n % 10 == 0 or n == 1:
            mem_check("generation (Llama loaded)", log=(n == 1 or n % RELOAD_EVERY == 0))
        if n % RELOAD_EVERY == 0:
            ollama_unload()
            print(f"  generate {n}/{len(todo)} (Llama unloaded, reloading)", flush=True)
    ollama_unload()
    out = {}
    for j in jobs:
        rec = cache.get(key_of(j))
        out[j] = rec["answer"] if rec else None
    return out, len(todo), psha


FINAL_RE = re.compile(r"^\s*FINAL\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
NOT_STATED_RE = re.compile(r"\b(not stated|cannot be determined|can't be determined|unknown|not specified|no information|unclear)\b", re.I)


def final_line(answer):
    m = FINAL_RE.findall(answer or "")
    return m[-1].strip().strip("*").strip() if m else None


def polarity(text):
    m = re.match(r"\W*(yes|no)\b", text.strip(), re.IGNORECASE)
    return m.group(1).lower() if m else None


def auto_score(answer, key):
    """'correct', 'incorrect' or 'undecided' (goes to the grading batch)."""
    fin = final_line(answer)
    if fin is None:
        return "incorrect"            # no FINAL line (5.1)
    if NOT_STATED_RE.search(fin):
        return "incorrect"            # every item has an answer key
    kp, fp = polarity(key), polarity(fin)
    if kp is not None:
        if fp is None:
            return "undecided"
        return "correct" if fp == kp else "incorrect"
    knums, fnums = set(NUM_RE.findall(key)), set(NUM_RE.findall(fin))
    if knums:
        if knums <= fnums:
            return "correct"
        if fnums and not (knums & fnums):
            return "incorrect"
        return "undecided"
    if norm(fin).lower().rstrip(".") == norm(key).lower().rstrip("."):
        return "correct"
    return "undecided"


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--items", required=True, choices=["qwen", "fable"])
    ap.add_argument("--test-run", action="store_true")
    ap.add_argument("--nli-model", default=NLI_PRIMARY)
    ap.add_argument("--tag", default="")
    ap.add_argument("--veto-rule", choices=["differ", "containment"], default=VETO_RULE)
    ap.add_argument("--no-hierarchy", action="store_true", help="the default (versions 0 and 1, and the frozen test-run version): no is-a table")
    ap.add_argument("--hierarchy", action="store_true", help="dev only: revision 2, compare condition sets after adding broader item categories (not selected)")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--limit", type=int, help="debugging: only the first N exception items")
    ap.add_argument("--no-generate", action="store_true", help="stop before answer generation")
    ap.add_argument("--generate-sample", type=int,
                    help="dev only: generate and score answers for a seeded random N of the exception items, "
                         "plus every dev exception the reference labeler confirmed")
    ap.add_argument("--pilot-contradictions", action="store_true",
                    help="dev only: add the six synthetic pilot contradictions (C01 to C06) to the false-veto check")
    args = ap.parse_args()
    globals()["VETO_RULE"] = args.veto_rule
    if args.hierarchy and args.no_hierarchy:
        sys.exit("--hierarchy and --no-hierarchy cannot be combined")
    globals()["HIERARCHY"] = args.hierarchy
    if args.split == "test" and (args.hierarchy or args.veto_rule != "containment"):
        sys.exit("REFUSED: the test run uses the frozen version (revision 1: strict containment, no is-a table)")

    if args.split == "test":
        if not args.test_run or not os.path.exists(os.path.join(KEYS_DIR, "FREEZE")):
            sys.exit("REFUSED: the test split runs once, after the freeze (needs --test-run and eval/keys/FREEZE)")
    name = f"{args.split}_{args.items}" + (f"_{args.tag}" if args.tag else "")
    out_dir = os.path.join(ROOT, "data", "results", "pipeline", name)
    os.makedirs(out_dir, exist_ok=True)
    timing, t_all = {}, time.time()
    note = (f"{args.split} split; " + ("annotator (Qwen) labels and questions, not validated: a pipeline check only"
                                       if args.items == "qwen" else "pairs confirmed by the reference labeler (Fable)"))
    print(f"run {name}: {note}")
    ollama = ollama_info()

    # ---- items
    t = time.time()
    items = load_items(args.split, args.items)
    exc = [it for it in items if it["type"] == "exception"]
    con = [it for it in items if it["type"] == "contradiction"]
    if (args.generate_sample or args.pilot_contradictions) and args.split != "dev":
        sys.exit("--generate-sample and --pilot-contradictions are dev-only")
    confirmed = fable_confirmed_dev() if args.split == "dev" else {}
    for it in items:
        it["source"] = "fable_confirmed" if (args.items == "fable" or it["item_id"] in confirmed) else "qwen_only"
    if args.pilot_contradictions:
        pilot = pilot_contradictions()
        con += pilot
        items += pilot
    if args.limit:
        exc = exc[:args.limit]
        items = exc + con
    mem_check("start")
    timing["items"] = time.time() - t
    print(f"items: {len(exc)} exception, {len(con)} contradiction pairs")

    # ---- retrieval
    t = time.time()
    corpus, index, n_current = build_corpus(items)
    with open(os.path.join(out_dir, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for c in corpus:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    ranked, reused = retrieve(exc, corpus, out_dir)
    timing["retrieve"] = time.time() - t
    print(f"corpus: {n_current} current chunks (distinct texts) + {len(corpus) - n_current} added from items; "
          f"retrieval {'reused from cache' if reused else 'computed'}")
    ctx = {it["item_id"]: [corpus[j]["text"] for j in ranked[it["item_id"]]] for it in exc}
    for it in exc:
        texts = [norm(x) for x in ctx[it["item_id"]]]
        it["rule_rank"] = texts.index(norm(it["rule_text"])) if norm(it["rule_text"]) in texts else None
        it["exc_rank"] = texts.index(norm(it["exception_text"])) if norm(it["exception_text"]) in texts else None
        it["co_retrieved"] = it["rule_rank"] is not None and it["exc_rank"] is not None

    # ---- C1
    t = time.time()
    pairs = set()
    for it in exc:
        tx = ctx[it["item_id"]]
        for i in range(len(tx)):
            for j in range(i + 1, len(tx)):
                pairs.add(tuple(sorted((tx[i], tx[j]))))
        pairs.add(tuple(sorted((it["rule_text"], it["exception_text"]))))
    for it in con:
        pairs.add(tuple(sorted((it["text_a"], it["text_b"]))))
    flags, n_nli, nli_rev = nli_flags(pairs, args.nli_model)
    nli_rev = nli_rev or hf_revision(args.nli_model)
    timing["c1"] = time.time() - t
    print(f"C1: {len(pairs)} distinct passage pairs, {n_nli} new NLI calls, {sum(flags.values())} pairs flagged")

    # ---- C1 filter, then C2 extraction for every passage in a flagged pair
    t = time.time()
    c1 = {it["item_id"]: run_filter(ctx[it["item_id"]], flags, None) for it in exc}
    need = set()          # every retrieved passage, and both sides of every eval pair
    for it in exc:
        need |= set(ctx[it["item_id"]]) | {it["rule_text"], it["exception_text"]}
    for it in con:
        need |= {it["text_a"], it["text_b"]}
    free_torch()
    mem_check("after c1, NLI model unloaded")
    timing["filter_c1"] = time.time() - t
    t = time.time()
    ex = load_extractor()
    conds, n_ext = extract_conditions(need, ex, args.parallel)
    timing["c2_extract"] = time.time() - t
    mem_check("after c2 extraction, Gemma unloaded")
    print(f"C2: {len(need)} passages (all retrieved passages and eval pair sides), {n_ext} new extractions, "
          f"{sum(v is None for v in conds.values())} failed, {sum(v == frozenset() for v in conds.values())} with no condition")

    t = time.time()
    veto = lambda x, y: is_veto(conds[x], conds[y])   # noqa: E731
    c2 = {it["item_id"]: run_filter(ctx[it["item_id"]], flags, veto) for it in exc}
    timing["filter_c2"] = time.time() - t

    # ---- retention (P1) and gap closed (P2)
    def retained(mask_visits, it):
        return bool(mask_visits[0][it["exc_rank"]])

    def both(mask_visits, it):
        return bool(mask_visits[0][it["exc_rank"]] and mask_visits[0][it["rule_rank"]])

    def gap(r1, r2):
        return None if r1 >= 1 else (r2 - r1) / (1 - r1)

    def retention_block(sub):
        co = [it for it in sub if it["co_retrieved"]]
        k1 = sum(retained(c1[it["item_id"]], it) for it in co)
        k2 = sum(retained(c2[it["item_id"]], it) for it in co)
        blk = {"exception_items": len(sub), "co_retrieved": rate(len(co), len(sub)),
               "retention_C0": rate(len(co), len(co)), "retention_C1": rate(k1, len(co)), "retention_C2": rate(k2, len(co)),
               "both_kept_C1": rate(sum(both(c1[it["item_id"]], it) for it in co), len(co)),
               "both_kept_C2": rate(sum(both(c2[it["item_id"]], it) for it in co), len(co)),
               "gap_closed": None}
        if co:
            g = gap(k1 / len(co), k2 / len(co))
            blk["gap_closed"] = None if g is None else round(g, 4)
        return blk, co

    report = {"run": name, "note": note, "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "settings": {"retriever": EMBED_MODEL, "k": TOP_K, "nli_model": args.nli_model, "nli_revision": nli_rev,
                           "extractor": EXTRACT_MODEL, "generator": ANSWER_MODEL, "ollama": ollama, "seed": SEED,
                           "c2_veto_rule": VETO_RULE, "c2_hierarchy": HIERARCHY, "c2_prompt_sha256": ex["prompt_sha"], "c2_vocabulary_sha256": ex["vocab_sha"]},
              "counts": {"exception_items": len(exc), "contradiction_pairs": len(con),
                         "corpus_current": n_current, "corpus_added": len(corpus) - n_current}}
    overall, co_items = retention_block(exc)
    report["retention"] = {"all": overall}
    groups = defaultdict(list)
    for it in exc:
        groups[f"org={it['org']}"].append(it)
        groups[f"kind={it['kind']}"].append(it)
    for g, sub in sorted(groups.items()):
        report["retention"][g] = retention_block(sub)[0]

    rng = random.Random(SEED)
    boots = []
    if co_items:
        r1 = [retained(c1[it["item_id"]], it) for it in co_items]
        r2 = [retained(c2[it["item_id"]], it) for it in co_items]
        n = len(co_items)
        for _ in range(N_BOOT):
            idx = [rng.randrange(n) for _ in range(n)]
            g = gap(sum(r1[i] for i in idx) / n, sum(r2[i] for i in idx) / n)
            if g is not None:
                boots.append(g)
        boots.sort()
        if boots:
            report["retention"]["all"]["gap_closed_bootstrap_ci95"] = [round(boots[int(0.025 * len(boots))], 4),
                                                                      round(boots[int(0.975 * len(boots)) - 1], 4)]
            report["retention"]["all"]["gap_closed_bootstrap_undefined"] = N_BOOT - len(boots)

    # ---- pair level: the rule/exception pair itself, and the contradiction pairs (P3)
    def pair_veto(x, y):
        return is_veto(conds.get(x), conds.get(y))

    exc_flagged = [it for it in exc if flags[frozenset((it["rule_text"], it["exception_text"]))]]
    exc_vetoed = [it for it in exc_flagged if pair_veto(it["rule_text"], it["exception_text"])]
    con_flagged = [it for it in con if flags[frozenset((it["text_a"], it["text_b"]))]]
    con_vetoed = [it for it in con_flagged if pair_veto(it["text_a"], it["text_b"])]
    report["pair_level"] = {
        "exception_pairs_flagged_by_C1": rate(len(exc_flagged), len(exc)),
        "exception_pairs_vetoed_among_flagged": rate(len(exc_vetoed), len(exc_flagged)),
        "contradiction_pairs_flagged_by_C1": rate(len(con_flagged), len(con)),
        "false_veto_rate_among_flagged_contradictions": rate(len(con_vetoed), len(con_flagged)),
        "veto_precision": rate(len(exc_vetoed), len(exc_vetoed) + len(con_vetoed)),
        "by_kind": {k: {"contradiction_flagged": rate(sum(it["kind"] == k for it in con_flagged), sum(it["kind"] == k for it in con)),
                        "false_veto": rate(sum(it["kind"] == k for it in con_vetoed), sum(it["kind"] == k for it in con_flagged))}
                    for k in sorted({it["kind"] for it in con})},
        "by_source": {k: {"contradiction_flagged": rate(sum(it["source"] == k for it in con_flagged), sum(it["source"] == k for it in con)),
                          "false_veto": rate(sum(it["source"] == k for it in con_vetoed), sum(it["source"] == k for it in con_flagged))}
                      for k in sorted({it["source"] for it in con})},
    }
    check = [it for it in con if it["source"] in ("fable_confirmed", "pilot_synthetic")]
    report["false_veto_check"] = {
        "note": "contradictions the reference labeler confirmed, plus the synthetic pilot contradictions if requested",
        "pairs": len(check),
        "flagged_by_C1": sum(it in con_flagged for it in check),
        "vetoed_by_C2_among_flagged": sum(it in con_vetoed for it in check),
        "would_veto_regardless_of_flag": sum(pair_veto(it["text_a"], it["text_b"]) for it in check),
        "detail": [{"item_id": it["item_id"], "source": it["source"], "org": it["org"],
                    "flagged": bool(flags[frozenset((it["text_a"], it["text_b"]))]),
                    "veto": bool(pair_veto(it["text_a"], it["text_b"])),
                    "conditions_a": sorted(map(list, conds[it["text_a"]])) if conds.get(it["text_a"]) is not None else None,
                    "conditions_b": sorted(map(list, conds[it["text_b"]])) if conds.get(it["text_b"]) is not None else None}
                   for it in check]}
    conf_exc = [it for it in exc if it["source"] == "fable_confirmed"]
    if conf_exc and args.items == "qwen":
        report["retention"]["source=fable_confirmed"] = retention_block(conf_exc)[0]
        report["pair_level"]["fable_confirmed_exception_pairs"] = {
            "flagged_by_C1": rate(sum(it in exc_flagged for it in conf_exc), len(conf_exc)),
            "vetoed_among_flagged": rate(sum(it in exc_vetoed for it in conf_exc), sum(it in exc_flagged for it in conf_exc))}

    # ---- random-veto control
    t = time.time()
    visits_c2 = [v for it in exc for v in c2[it["item_id"]][1]]
    evaluated = len(visits_c2) + len(con_flagged)
    vetoed = sum(v[2] for v in visits_c2) + len(con_vetoed)
    p_veto = vetoed / evaluated if evaluated else 0.0
    rand_ret, rand_fv, rand_gap = [], [], []
    r1_all = (sum(retained(c1[it["item_id"]], it) for it in co_items) / len(co_items)) if co_items else None
    for s in range(N_RANDOM):
        r = random.Random(f"random_veto:{SEED}:{s}")
        decided = {}

        def rv(x, y):
            k = frozenset((x, y))
            if k not in decided:
                decided[k] = r.random() < p_veto
            return decided[k]

        if co_items:
            kept = sum(run_filter(ctx[it["item_id"]], flags, rv)[0][it["exc_rank"]] for it in co_items) / len(co_items)
            rand_ret.append(kept)
            g = gap(r1_all, kept)
            if g is not None:
                rand_gap.append(g)
        if con_flagged:
            rand_fv.append(sum(rv(it["text_a"], it["text_b"]) for it in con_flagged) / len(con_flagged))

    def spread(xs):
        xs = sorted(xs)
        return None if not xs else {"mean": round(sum(xs) / len(xs), 4),
                                    "interval95": [round(xs[int(0.025 * len(xs))], 4), round(xs[int(0.975 * len(xs)) - 1], 4)]}

    report["random_veto"] = {"seeds": N_RANDOM, "veto_rate_used": round(p_veto, 4),
                             "c2_vetoes": vetoed, "c2_flagged_pairs_evaluated": evaluated,
                             "retention": spread(rand_ret), "gap_closed": spread(rand_gap), "false_veto_rate": spread(rand_fv)}
    timing["random_veto"] = time.time() - t

    # ---- write the filter table
    rows = []
    for it in exc:
        m1, v1 = c1[it["item_id"]]
        m2, v2 = c2[it["item_id"]]
        rows.append({"item_id": it["item_id"], "org": it["org"], "kind": it["kind"], "rule_rank": it["rule_rank"],
                     "exception_rank": it["exc_rank"], "co_retrieved": int(it["co_retrieved"]),
                     "kept_C1": sum(m1), "kept_C2": sum(m2), "flagged_visits_C1": len(v1), "vetoes_C2": sum(v[2] for v in v2),
                     "exception_kept_C1": int(m1[it["exc_rank"]]) if it["co_retrieved"] else "",
                     "exception_kept_C2": int(m2[it["exc_rank"]]) if it["co_retrieved"] else "",
                     "pair_flagged": int(flags[frozenset((it["rule_text"], it["exception_text"]))]),
                     "pair_vetoed": int(pair_veto(it["rule_text"], it["exception_text"]))})
    write_csv(os.path.join(out_dir, "filter.csv"), rows, list(rows[0].keys()) if rows else ["item_id"])
    write_csv(os.path.join(out_dir, "items.csv"), items, ["item_id", "type", "org", "kind", "narrower", "question", "answer_key"])

    # ---- generation
    if not args.no_generate:
        t = time.time()
        gen_items = exc
        if args.generate_sample and args.generate_sample < len(exc):
            sample_seed = f"generation_sample:{args.split}:{SEED}"
            ids = sorted(it["item_id"] for it in exc)
            picked = set(random.Random(sample_seed).sample(ids, args.generate_sample))
            extra = {it["item_id"] for it in exc if it["source"] == "fable_confirmed"} - picked
            gen_items = [it for it in exc if it["item_id"] in picked | extra]
            report["generation_sample"] = {"seed": sample_seed, "sampled": len(picked), "of": len(ids),
                                           "fable_confirmed_added": len(extra), "items_generated": len(gen_items),
                                           "draw": "random.Random(seed).sample(sorted exception item ids, sampled)"}
            print(f"generation sample: {len(picked)} of {len(ids)} (seed {sample_seed}) + {len(extra)} confirmed = {len(gen_items)}")
        gen_ids = {it["item_id"] for it in gen_items}
        mem_check("before generation")
        contexts = {}
        for it in gen_items:
            tx = ctx[it["item_id"]]
            contexts[(it["item_id"], "C0")] = tuple(tx)
            contexts[(it["item_id"], "C1")] = tuple(x for x, keep in zip(tx, c1[it["item_id"]][0]) if keep)
            contexts[(it["item_id"], "C2")] = tuple(x for x, keep in zip(tx, c2[it["item_id"]][0]) if keep)
        q_of = {it["item_id"]: it["question"] for it in gen_items}
        jobs = {(q_of[i], passages) for (i, _), passages in contexts.items()}
        answers, n_gen, answer_prompt_sha = generate_answers(jobs, args.parallel)
        timing["generate"] = time.time() - t
        mem_check("after generation, Llama unloaded")
        report["settings"]["answer_prompt_sha256"] = answer_prompt_sha
        print(f"generation: {len(jobs)} distinct (question, context) jobs, {n_gen} new")

        # ---- scoring
        t = time.time()
        key_of = {it["item_id"]: it["answer_key"] for it in exc}
        grades_path = os.path.join(out_dir, "grading_batch_grades.csv")
        graded = {}
        if os.path.exists(grades_path):
            graded = {r["grade_id"]: r["grade"].strip().lower() for r in read_csv(grades_path)}
        arows, undecided = [], {}
        for it in gen_items:
            for cnd in CONDITIONS:
                ans = answers[(it["question"], contexts[(it["item_id"], cnd)])]
                auto = auto_score(ans, it["answer_key"])
                gid = "g-" + sha(it["question"], it["answer_key"], final_line(ans) or "")[:12]
                if auto == "undecided":
                    undecided[gid] = {"grade_id": gid, "question": it["question"], "answer_key": it["answer_key"],
                                      "answer": final_line(ans)}
                final = auto if auto != "undecided" else graded.get(gid, "undecided")
                arows.append({"item_id": it["item_id"], "condition": cnd, "co_retrieved": int(it["co_retrieved"]),
                              "final_line": final_line(ans) or "", "auto": auto, "grade_id": gid if auto == "undecided" else "",
                              "score": final, "answer": ans or ""})
        write_csv(os.path.join(out_dir, "answers.csv"), arows, list(arows[0].keys()) if arows else ["item_id"])
        batch = sorted(undecided.values(), key=lambda r: r["grade_id"])
        random.Random(f"grading:{SEED}").shuffle(batch)
        write_csv(os.path.join(out_dir, "grading_batch.csv"), batch, ["grade_id", "question", "answer_key", "answer"])
        timing["score"] = time.time() - t

        by = defaultdict(dict)
        for r in arows:
            by[r["item_id"]][r["condition"]] = r["score"]

        def accuracy_block(ids):
            blk = {}
            for cnd in CONDITIONS:
                sc = [by[i][cnd] for i in ids]
                dec = [s for s in sc if s != "undecided"]
                blk[cnd] = {"correct": sum(s == "correct" for s in sc), "incorrect": sum(s == "incorrect" for s in sc),
                            "undecided": sum(s == "undecided" for s in sc), "n": len(sc),
                            "accuracy_on_decided": rate(sum(s == "correct" for s in dec), len(dec))}
            tests = []
            for a, b in (("C2", "C1"), ("C1", "C0")):
                ok = [i for i in ids if by[i][a] != "undecided" and by[i][b] != "undecided"]
                bb = sum(by[i][a] == "correct" and by[i][b] == "incorrect" for i in ok)
                cc = sum(by[i][a] == "incorrect" and by[i][b] == "correct" for i in ok)
                tests.append({"comparison": f"{a} vs {b}", "paired_items": len(ok), f"{a}_only_correct": bb,
                              f"{b}_only_correct": cc, "mcnemar_exact_p": round(mcnemar_exact(bb, cc), 4)})
            for tst, adj in zip(tests, holm([x["mcnemar_exact_p"] for x in tests])):
                tst["holm_p"] = round(adj, 4)
            blk["tests"] = tests
            return blk

        report["answers"] = {"all_exception_items": accuracy_block([it["item_id"] for it in gen_items]),
                             "co_retrieved_items": accuracy_block([it["item_id"] for it in co_items if it["item_id"] in gen_ids]),
                             "fable_confirmed_items": accuracy_block([it["item_id"] for it in gen_items if it["source"] == "fable_confirmed"]),
                             "exception_dropped_by_C1_items": accuracy_block([it["item_id"] for it in co_items if it["item_id"] in gen_ids
                                                                              and not retained(c1[it["item_id"]], it)]),
                             "auto_decided_share": round(sum(r["auto"] != "undecided" for r in arows) / len(arows), 4) if arows else None,
                             "grading_batch_rows": len(batch), "grades_applied": sum(1 for r in arows if r["grade_id"] and r["score"] != "undecided"),
                             "no_final_line": sum(1 for r in arows if not r["final_line"])}

    timing["total"] = time.time() - t_all
    report["runtime_seconds"] = {k: round(v, 1) for k, v in timing.items()}
    report["memory"] = MEMLOG
    report["settings"]["ollama_runtime"] = {"url": OLLAMA_URL, "server_env": "OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1",
                                            "requests_at_a_time": 1, "num_gpu": NUM_GPU, "reload_every": RELOAD_EVERY,
                                            "extract_num_ctx": EXTRACT_NUM_CTX, "answer_num_ctx": ANSWER_NUM_CTX,
                                            "loaded": LOADED, "longest_prompt_tokens_this_run": dict(PROMPT_TOKENS)}
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print("runtime (s):", report["runtime_seconds"])
    print(f"wrote {os.path.relpath(out_dir, ROOT)}")


if __name__ == "__main__":
    main()
