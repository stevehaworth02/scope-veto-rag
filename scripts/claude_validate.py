#!/usr/bin/env python
"""Reference labels for the validation sample from Claude (pre-registration 3.4,
amendment of Dec 4, 2026).

    python scripts/claude_validate.py build-prompt   write and freeze the prompt (once)
    python scripts/claude_validate.py estimate       print the cost estimate; no API call
    python scripts/claude_validate.py run            print the estimate and stop
    python scripts/claude_validate.py run --approved label every pair that has no saved response
    python scripts/claude_validate.py export         saved responses -> eval/cache/claude_labels_validation.csv

What the model sees: the frozen prompt and, per pair, sentence A and sentence B
from eval/validation_items.csv. Nothing else is read by this script: not the
annotator's labels, not the sample key (strata, similarity), not any NLI output.

The prompt is eval/claude_validation_prompt.md: a fixed frame around sections 1
to 4 of eval/GUIDELINES.md, copied verbatim. Its sha256 is recorded in
eval/claude_validator.json together with the model and request settings, and
`run` refuses to start if the file no longer matches.

One response per pair, saved to eval/cache/claude_validation/<item_id>.json with
the model, prompt hash and timestamp. A pair that has a saved response is never
sent again, whatever the response was (a refusal or an unparseable answer stays
as that pair's result and the pair is reported as unlabeled). Only a request
that returned no response at all (network or API error) is retried on the next
run.

ANTHROPIC_API_KEY is read from the environment.
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import LABEL_COLUMNS, LABELS, parse_label, read_csv, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITEMS = os.path.join(ROOT, "eval", "validation_items.csv")
GUIDELINES = os.path.join(ROOT, "eval", "GUIDELINES.md")
PROMPT = os.path.join(ROOT, "eval", "claude_validation_prompt.md")
CONFIG = os.path.join(ROOT, "eval", "claude_validator.json")
CACHE_DIR = os.path.join(ROOT, "eval", "cache", "claude_validation")
LABELS_OUT = os.path.join(ROOT, "eval", "cache", "claude_labels_validation.csv")

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 16000
WORKERS = 4
# USD per million tokens for claude-opus-5-5 (Anthropic price list as of Nov 2026).
PRICE_IN, PRICE_OUT = 4.00, 20.00

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "narrower_side": {"type": "string", "enum": ["A", "B", "none"]},
    },
    "required": ["label", "narrower_side"],
    "additionalProperties": False,
}

PROMPT_HEAD = """\
You are labeling pairs of policy provisions for a research study. For each pair you receive two texts, Sentence A and Sentence B, and nothing else. Apply the annotation guidelines below exactly and give the pair exactly one label.

The guidelines are sections 1 to 4 of the project's annotation guidelines, copied word for word. They were written for human annotators and mention a note field. No note is requested here: where the guidelines say to write something in the note, apply the rule to choose the label and write nothing.

<guidelines>
"""
PROMPT_TAIL = """\
</guidelines>

Answer with JSON that has exactly two fields:

- "label": one of "Exception", "Contradiction", "Restatement", "No conflict".
- "narrower_side": "A" or "B" when the label is Exception (the provision whose cases are inside the other's), and "none" for every other label.
"""


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def guideline_sections():
    """Sections 1 to 4 of eval/GUIDELINES.md, verbatim."""
    with open(GUIDELINES, encoding="utf-8") as f:
        text = f.read()
    start, end = text.index("## 1. "), text.index("## 5. ")
    return text[start:end].strip() + "\n"


def cmd_build_prompt(args):
    if os.path.exists(PROMPT) or os.path.exists(CONFIG):
        sys.exit("the prompt is already frozen (eval/claude_validation_prompt.md / eval/claude_validator.json exist)")
    prompt = PROMPT_HEAD + guideline_sections() + PROMPT_TAIL
    with open(PROMPT, "w", encoding="utf-8", newline="\n") as f:
        f.write(prompt)
    with open(GUIDELINES, "rb") as f:
        guidelines_sha = hashlib.sha256(f.read()).hexdigest()
    cfg = {
        "role": "reference labeler for the validation sample (pre-registration 3.4, amendment of Dec 4, 2026)",
        "backend": "anthropic",
        "model": MODEL,
        "prompt": "eval/claude_validation_prompt.md",
        "frozen_prompt_sha256": sha256_text(prompt),
        "frozen_on": datetime.now(timezone.utc).date().isoformat(),
        "built_from": {"file": "eval/GUIDELINES.md", "sections": "1 to 4, verbatim", "sha256": guidelines_sha},
        "request": {
            "effort": EFFORT,
            "max_tokens": MAX_TOKENS,
            "output": "JSON schema constrained (output_config.format): label, narrower_side",
            "temperature": "not sent: claude-opus-5-5 rejects temperature, top_p and top_k, so sampling cannot be "
                           "pinned; each pair is requested once and the saved response is final",
            "thinking": "adaptive (always on for this model; cannot be disabled)",
            "fallback_model": "none: a refusal is saved as that pair's result, never rerouted to another model",
        },
        "input_per_pair": "Sentence A and Sentence B from eval/validation_items.csv; nothing else",
        "cache": "eval/cache/claude_validation/<item_id>.json, one response per pair, never re-requested",
    }
    with open(CONFIG, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(f"prompt frozen: eval/claude_validation_prompt.md  sha256 {cfg['frozen_prompt_sha256']}")


def load_prompt():
    if not (os.path.exists(PROMPT) and os.path.exists(CONFIG)):
        sys.exit("no frozen prompt: run `claude_validate.py build-prompt` first")
    with open(PROMPT, encoding="utf-8") as f:   # universal newlines: a CRLF checkout hashes the same
        prompt = f.read()
    with open(CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    sha = sha256_text(prompt)
    if sha != cfg["frozen_prompt_sha256"]:
        sys.exit(f"eval/claude_validation_prompt.md does not match the frozen hash ({sha[:16]} != "
                 f"{cfg['frozen_prompt_sha256'][:16]})")
    if cfg["model"] != MODEL:
        sys.exit(f"eval/claude_validator.json names {cfg['model']}, this script uses {MODEL}")
    return prompt, sha


def load_items():
    if not os.path.exists(ITEMS):
        sys.exit("eval/validation_items.csv not found: draw the sample with scripts/sample_validation.py first")
    return [{"item_id": r["item_id"], "text_a": r["text_a"], "text_b": r["text_b"]} for r in read_csv(ITEMS)]


def user_message(it):
    return f"Sentence A:\n{it['text_a']}\n\nSentence B:\n{it['text_b']}"


def text_sha(it):
    sep = chr(10) + chr(31) + chr(10)
    return sha256_text(it["text_a"] + sep + it["text_b"])


def cache_path(item_id):
    return os.path.join(CACHE_DIR, f"{item_id}.json")


def pending(items):
    return [it for it in items if not os.path.exists(cache_path(it["item_id"]))]


def estimate(items, prompt):
    """Offline estimate. Input is counted at 3 characters per token, which overstates it for English
    text. Output is mostly the model's own reasoning, which cannot be known in advance, so a typical
    and a high figure per pair are shown."""
    todo = pending(items)
    tok_in = sum((len(prompt) + len(user_message(it))) / 3 + 60 for it in todo)
    typical, high = 600, 2500
    lo = tok_in / 1e6 * PRICE_IN + len(todo) * typical / 1e6 * PRICE_OUT
    hi = tok_in / 1e6 * PRICE_IN + len(todo) * high / 1e6 * PRICE_OUT
    print(f"pairs in the sample: {len(items)}; already answered: {len(items) - len(todo)}; to send: {len(todo)}")
    print(f"model {MODEL}, effort {EFFORT}, ${PRICE_IN:.2f} per million input tokens, "
          f"${PRICE_OUT:.2f} per million output tokens")
    print(f"input: about {tok_in:,.0f} tokens (${tok_in / 1e6 * PRICE_IN:.2f})")
    print(f"output: {typical} tokens per pair typical, {high} high, reasoning included")
    print(f"estimated cost: ${lo:.2f} typical, up to about ${hi:.2f}")
    return todo


def query(client, prompt, prompt_sha, it):
    """One request. Returns the saved record, or None when no response came back."""
    import anthropic
    try:
        resp = client.messages.create(
            model=MODEL, max_tokens=MAX_TOKENS, system=prompt,
            messages=[{"role": "user", "content": user_message(it)}],
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
        )
    except anthropic.APIStatusError as e:
        print(f"  {it['item_id']}: API error {e.status_code}, nothing saved: {e.message}", file=sys.stderr)
        return None
    except anthropic.APIConnectionError as e:
        print(f"  {it['item_id']}: connection error, nothing saved: {e}", file=sys.stderr)
        return None
    rec = {
        "item_id": it["item_id"], "model": MODEL, "model_returned": resp.model, "effort": EFFORT,
        "prompt_sha256": prompt_sha, "text_sha256": text_sha(it),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": resp._request_id, "stop_reason": resp.stop_reason,
        "raw_response": resp.to_dict(), "raw_text": None, "parsed": None, "error": None,
    }
    try:
        if resp.stop_reason == "refusal":
            raise ValueError("refusal")
        if resp.stop_reason != "end_turn":
            raise ValueError(f"stop_reason {resp.stop_reason}")
        rec["raw_text"] = next(b.text for b in resp.content if b.type == "text")
        data = json.loads(rec["raw_text"])
        side = "" if data["narrower_side"] == "none" else data["narrower_side"]
        name, s = parse_label(data["label"], side)
        rec["parsed"] = {"label": name, "narrower_side": s}
    except Exception as e:  # the response exists, so it is saved and final; the pair is unlabeled
        rec["error"] = f"{e.__class__.__name__}: {e}"[:500]
    with open(cache_path(it["item_id"]), "x", encoding="utf-8") as f:  # "x": never overwrite a response
        json.dump(rec, f, ensure_ascii=False, indent=1)
    return rec


def cmd_estimate(args):
    prompt, _ = load_prompt()
    estimate(load_items(), prompt)


def cmd_run(args):
    prompt, prompt_sha = load_prompt()
    items = load_items()
    todo = estimate(items, prompt)
    if not args.approved:
        print("\nNothing was sent. Run again with --approved to start.")
        return
    if not todo:
        print("every pair already has a saved response")
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set in the environment")
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=5)
    os.makedirs(CACHE_DIR, exist_ok=True)
    done = saved = failed = 0
    tok_in = tok_out = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for rec in pool.map(lambda it: query(client, prompt, prompt_sha, it), todo):
            done += 1
            if rec is None:
                failed += 1
            else:
                saved += 1
                usage = rec["raw_response"].get("usage", {})
                tok_in += usage.get("input_tokens", 0) or 0
                tok_out += usage.get("output_tokens", 0) or 0
            if done % 20 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}", flush=True)
    cost = tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT
    print(f"saved {saved} responses; {failed} requests returned nothing and can be run again")
    print(f"tokens: {tok_in:,} input, {tok_out:,} output; cost at list price ${cost:.2f}")
    cmd_export(args)


def cmd_export(args):
    items = load_items()
    _, prompt_sha = load_prompt()
    rows, missing, unlabeled, other = [], [], [], []
    for it in items:
        p = cache_path(it["item_id"])
        if not os.path.exists(p):
            missing.append(it["item_id"])
            continue
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        if rec["prompt_sha256"] != prompt_sha or rec["model"] != MODEL or rec["text_sha256"] != text_sha(it):
            other.append(it["item_id"])
        if rec["parsed"]:
            rows.append({"item_id": it["item_id"], "label": rec["parsed"]["label"],
                         "narrower_side": rec["parsed"]["narrower_side"], "note": ""})
        else:
            unlabeled.append(it["item_id"])
    write_csv(LABELS_OUT, rows, LABEL_COLUMNS)
    print(f"Claude labels: {len(rows)} of {len(items)} -> {os.path.relpath(LABELS_OUT, ROOT)}")
    if unlabeled:
        print(f"  unlabeled (response saved, no valid label): {len(unlabeled)}: {', '.join(unlabeled)}")
    if missing:
        print(f"  no response yet: {len(missing)}")
    if other:
        print(f"  WARNING: {len(other)} saved responses were made with a different prompt, model or text: "
              f"{', '.join(other)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-prompt")
    sub.add_parser("estimate")
    r = sub.add_parser("run")
    r.add_argument("--approved", action="store_true", help="send the requests; without it only the estimate prints")
    sub.add_parser("export")
    args = ap.parse_args()
    {"build-prompt": cmd_build_prompt, "estimate": cmd_estimate, "run": cmd_run, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
