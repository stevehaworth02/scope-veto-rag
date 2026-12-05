#!/usr/bin/env python
"""Excel sheets for the validation sample (pre-registration 3.4, amendment of
Dec 4, 2026).

Human spot check: 40 different pairs from the 165, 10 per labeler

    python scripts/make_validation_sheets.py spotcheck --seed 20261023

    -> eval/spotcheck_<name>.xlsx           tab "Pairs": Pair ID, Sentence A, Sentence B, Label,
                                            Narrower side (both empty); tab "Label definitions".
                                            No model label appears anywhere.
    -> eval/keys/spotcheck_assignment.csv   item_id, labeler

    The 40 are random.Random("spotcheck:<seed>").sample of the sample's item ids
    (sorted), dealt in that order, 10 each, to the labelers in the order given.
    This reads eval/validation_items.csv only, so it does not depend on any label.

Dev's adjudication sheet: every pair on which the two models' labels differ

    python scripts/make_validation_sheets.py adjudication --seed 20261023

    -> eval/adjudication_dev.xlsx           Pair ID, Sentence A, Sentence B, Label 1, Label 2,
                                            Dev's choice (empty). Label 1 / Label 2 hold the two
                                            models' labels in random order per row; row order is
                                            shuffled; nothing says which model gave which.
    -> eval/keys/adjudication_dev_key.csv   item_id, label_1_source, label_2_source. Dev never
                                            opens this file.

    Order and row shuffle use random.Random("adjudication:<seed>"). A label counts
    as matching only when the label and the narrower side both match.

Neither command overwrites an existing sheet.
"""
import argparse
import os
import random
import sys

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import format_label, key, read_csv, read_labels, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "eval")
ITEMS = os.path.join(EVAL, "validation_items.csv")
GUIDELINES = os.path.join(EVAL, "GUIDELINES.md")
LABELERS = ["Steven", "Shri", "Dev", "Rinkle"]
PER_LABELER = 10


def load_items():
    return {r["item_id"]: r for r in read_csv(ITEMS)}


def put(ws, row, col, value, wrap=True, bold=False):
    """Write text as text: a value starting with '=' must not become a formula."""
    c = ws.cell(row=row, column=col)
    c.value = ILLEGAL_CHARACTERS_RE.sub("", value)
    c.data_type = "s"
    c.alignment = Alignment(wrap_text=wrap, vertical="top")
    if bold:
        c.font = Font(bold=True)
    return c


def header(ws, names, widths):
    for n, (name, width) in enumerate(zip(names, widths), start=1):
        put(ws, 1, n, name, bold=True)
        ws.column_dimensions[ws.cell(row=1, column=n).column_letter].width = width
    ws.freeze_panes = "A2"


def definitions_tab(wb):
    """Sections 2 to 4 of eval/GUIDELINES.md (labels, decision procedure, edge rules), as written."""
    with open(GUIDELINES, encoding="utf-8") as f:
        text = f.read()
    body = text[text.index("## 2. "):text.index("## 5. ")].strip()
    ws = wb.create_sheet("Label definitions")
    ws.column_dimensions["A"].width = 150
    put(ws, 1, 1, "Give every pair exactly one label: Exception, Contradiction, Restatement or No conflict. "
                  "For Exception, also give the narrower side (A or B). Label from the two texts alone.", bold=True)
    row = 3
    for line in body.splitlines():
        line = line.rstrip()
        if not line:
            row += 1
            continue
        if set(line) <= set("|- "):   # markdown table rule
            continue
        is_heading = line.startswith("## ")
        line = line.lstrip("# ").replace("**", "")
        if line.startswith("|"):
            line = "   ".join(c.strip() for c in line.strip("|").split("|"))
        put(ws, row, 1, line, bold=is_heading)
        row += 1


def cmd_spotcheck(args):
    key_path = os.path.join(EVAL, "keys", "spotcheck_assignment.csv")
    paths = {name: os.path.join(EVAL, f"spotcheck_{name.lower()}.xlsx") for name in LABELERS}
    existing = [p for p in list(paths.values()) + [key_path] if os.path.exists(p)]
    if existing:
        sys.exit("spot-check files already exist; not redrawn: " + ", ".join(os.path.relpath(p, ROOT) for p in existing))
    items = load_items()
    rng = random.Random(f"spotcheck:{args.seed}")
    drawn = rng.sample(sorted(items), PER_LABELER * len(LABELERS))
    assignment = []
    for n, name in enumerate(LABELERS):
        mine = drawn[n * PER_LABELER:(n + 1) * PER_LABELER]
        wb = Workbook()
        ws = wb.active
        ws.title = "Pairs"
        header(ws, ["Pair ID", "Sentence A", "Sentence B", "Label", "Narrower side"], [14, 70, 70, 18, 16])
        for row, i in enumerate(mine, start=2):
            put(ws, row, 1, i)
            put(ws, row, 2, items[i]["text_a"])
            put(ws, row, 3, items[i]["text_b"])
            assignment.append({"item_id": i, "labeler": name})
        last = len(mine) + 1
        labels = DataValidation(type="list", formula1='"Exception,Contradiction,Restatement,No conflict"', allow_blank=True)
        sides = DataValidation(type="list", formula1='"A,B,none"', allow_blank=True)
        ws.add_data_validation(labels)
        ws.add_data_validation(sides)
        labels.add(f"D2:D{last}")
        sides.add(f"E2:E{last}")
        definitions_tab(wb)
        wb.save(paths[name])
        print(f"{name}: {len(mine)} pairs -> {os.path.relpath(paths[name], ROOT)}")
    write_csv(key_path, assignment, ["item_id", "labeler"])
    print(f"assignment: {os.path.relpath(key_path, ROOT)}")


def cmd_adjudication(args):
    sheet_path = os.path.join(EVAL, "adjudication_dev.xlsx")
    key_path = os.path.join(EVAL, "keys", "adjudication_dev_key.csv")
    existing = [p for p in (sheet_path, key_path) if os.path.exists(p)]
    if existing:
        sys.exit("adjudication files already exist; not rebuilt: " + ", ".join(os.path.relpath(p, ROOT) for p in existing))
    items = load_items()
    claude, qwen = read_labels(args.claude), read_labels(args.qwen)
    missing = sorted(i for i in items if i not in claude or i not in qwen)
    rng = random.Random(f"adjudication:{args.seed}")
    rows = []
    for i in sorted(items):
        if i in missing or key(*claude[i][:2]) == key(*qwen[i][:2]):
            continue
        cands = [("claude", format_label(*claude[i][:2])), ("qwen", format_label(*qwen[i][:2]))]
        rng.shuffle(cands)
        rows.append({"item_id": i, "label_1": cands[0][1], "label_2": cands[1][1],
                     "label_1_source": cands[0][0], "label_2_source": cands[1][0]})
    rng.shuffle(rows)
    wb = Workbook()
    ws = wb.active
    ws.title = "Pairs"
    header(ws, ["Pair ID", "Sentence A", "Sentence B", "Label 1", "Label 2",
                "Dev's choice (1, 2, or write the correct label)"], [14, 70, 70, 18, 18, 30])
    for row, r in enumerate(rows, start=2):
        put(ws, row, 1, r["item_id"])
        put(ws, row, 2, items[r["item_id"]]["text_a"])
        put(ws, row, 3, items[r["item_id"]]["text_b"])
        put(ws, row, 4, r["label_1"])
        put(ws, row, 5, r["label_2"])
    definitions_tab(wb)
    wb.save(sheet_path)
    write_csv(key_path, rows, ["item_id", "label_1_source", "label_2_source"])
    print(f"{len(items) - len(missing)} pairs labeled by both; {len(rows)} disagreements -> "
          f"{os.path.relpath(sheet_path, ROOT)}")
    print(f"key (Dev never opens): {os.path.relpath(key_path, ROOT)}")
    if missing:
        print(f"not labeled by both, left out: {len(missing)}: {', '.join(missing)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spotcheck")
    s.add_argument("--seed", type=int, required=True)
    a = sub.add_parser("adjudication")
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--claude", default=os.path.join(EVAL, "cache", "claude_labels_validation.csv"))
    a.add_argument("--qwen", default=os.path.join(EVAL, "cache", "ai_labels_test.csv"))
    args = ap.parse_args()
    (cmd_spotcheck if args.cmd == "spotcheck" else cmd_adjudication)(args)


if __name__ == "__main__":
    main()
