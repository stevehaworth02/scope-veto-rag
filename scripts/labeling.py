"""Shared helpers for the annotation protocol (pre-registration 3.1 / 3.4).

Label set (exactly one per pair):
    Exception (A) | Exception (B) | Contradiction | Restatement | No conflict

Files
    items file      item_id, domain, item_type, text_a, text_b [, ...]   (eval/keys/ or eval/)
    label file      item_id, label, narrower_side, note [, ...]          (any annotator's output)
    blind sheet     item_id, text_a, text_b, your_label, narrower_side, note
    adjudication    item_id, text_a, text_b, label_1, label_2, your_choice, correct_label, narrower_side, note
"""
import csv
import re
from collections import Counter

LABELS = ("Exception", "Contradiction", "Restatement", "No conflict")
BLIND_COLUMNS = ["item_id", "text_a", "text_b", "your_label", "narrower_side", "note"]
ADJUDICATION_COLUMNS = ["item_id", "text_a", "text_b", "label_1", "label_2", "your_choice",
                        "correct_label", "narrower_side", "note"]
LABEL_COLUMNS = ["item_id", "label", "narrower_side", "note"]

_CANON = {
    "exception": "Exception", "contradiction": "Contradiction", "restatement": "Restatement",
    "no conflict": "No conflict", "noconflict": "No conflict", "no_conflict": "No conflict",
    "no-conflict": "No conflict", "none": "No conflict",
}


def parse_label(text, side=""):
    """'Exception (B)' -> ('Exception', 'B'); 'Contradiction' -> ('Contradiction', '').

    A side given separately (sheet column) is used when the label string has none.
    Returns ('', '') for blank input. Raises ValueError for an unknown label or a
    side on a non-Exception label, or an Exception with no side.
    """
    t = (text or "").strip()
    if not t:
        return "", ""
    m = re.fullmatch(r"\s*([A-Za-z_\- ]+?)\s*(?:\(\s*([ABab])\s*\))?\s*", t)
    if not m:
        raise ValueError(f"unparseable label: {text!r}")
    name = _CANON.get(m.group(1).strip().lower())
    if name is None:
        raise ValueError(f"unknown label: {text!r}")
    s = (m.group(2) or side or "").strip().upper()
    if name == "Exception" and s not in ("A", "B"):
        raise ValueError(f"Exception needs a narrower side A or B: {text!r} / side={side!r}")
    if name != "Exception" and s:
        raise ValueError(f"{name} takes no narrower side: {text!r} / side={side!r}")
    return name, (s if name == "Exception" else "")


def format_label(name, side=""):
    return f"{name} ({side})" if name == "Exception" else name


def key(name, side=""):
    """The comparison key: label and narrower side must both match."""
    return format_label(name, side)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, quoting=csv.QUOTE_ALL, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def read_labels(path):
    """Label file or filled blind sheet -> {item_id: (label, side, note)}. Blank rows are skipped."""
    out = {}
    for r in read_csv(path):
        raw = r.get("label", r.get("your_label", ""))
        name, side = parse_label(raw, r.get("narrower_side", ""))
        if name:
            out[r["item_id"]] = (name, side, r.get("note", ""))
    return out


def cohen_kappa(keys_a, keys_b):
    """Multi-class Cohen's kappa over aligned label keys."""
    n = len(keys_a)
    if n == 0:
        return float("nan"), 0, float("nan")
    po = sum(1 for a, b in zip(keys_a, keys_b) if a == b) / n
    ca, cb = Counter(keys_a), Counter(keys_b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    kappa = float("nan") if pe == 1 else (po - pe) / (1 - pe)
    return kappa, n, po
