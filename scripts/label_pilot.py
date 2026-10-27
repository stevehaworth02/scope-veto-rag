#!/usr/bin/env python
"""Interactive terminal labeler for a blind labeling sheet.

    python scripts/label_pilot.py                       # eval/pilot_human_labels.csv
    python scripts/label_pilot.py --sheet eval/validation_blind.csv

Shows one pair at a time (text A, text B, progress) and takes one keypress:
    E  Exception      then A or B for the narrower side, then an optional note
    C  Contradiction  then an optional note
    R  Restatement    then an optional note
    N  No conflict    then an optional note
    B  back one item (shows its current label; relabel or press Enter to keep)
    Q  quit (everything so far is already saved)

The sheet is rewritten after every item with exactly its own columns
(item_id, text_a, text_b, your_label, narrower_side, note), so the session is
resumable: it starts at the first unlabeled item. Labels are written as
"Exception" + narrower_side A/B, "Contradiction", "Restatement", "No conflict".
Nothing but the sheet's opaque ids and the two texts is shown.
"""
import argparse
import os
import shutil
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeling import BLIND_COLUMNS, read_csv, write_csv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = {"e": "Exception", "c": "Contradiction", "r": "Restatement", "n": "No conflict"}

if os.name == "nt":
    import msvcrt

    def getkey():
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):          # arrow/function keys: swallow the second byte
            msvcrt.getwch()
            return ""
        return ch
else:
    def getkey():
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            return sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def wrap(text, width):
    return "\n".join(textwrap.fill(p, width=width) for p in text.split("\n"))


def show(row, idx, total, width):
    print("\n" + "=" * width)
    print(f"[{idx + 1}/{total}]  {row['item_id']}")
    print("-" * width)
    print("A:")
    print(wrap(row["text_a"], width))
    print()
    print("B:")
    print(wrap(row["text_b"], width))
    print("-" * width)
    if row.get("your_label"):
        side = f" ({row['narrower_side']})" if row.get("narrower_side") else ""
        print(f"current label: {row['your_label']}{side}" + (f"   note: {row['note']}" if row.get("note") else ""))
    print("E Exception   C Contradiction   R Restatement   N No conflict   B back   Q quit")


def ask_side():
    while True:
        print("narrower side? A or B: ", end="", flush=True)
        k = getkey().lower()
        print(k.upper() if k in ("a", "b") else "")
        if k in ("a", "b"):
            return k.upper()
        if k in ("\x03", "q"):
            return None


def ask_note(current=""):
    try:
        note = input(f"note (optional, Enter to keep '{current}'): " if current else "note (optional, Enter for none): ")
    except EOFError:
        return current
    return note.strip() if note.strip() else current


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", default=os.path.join(ROOT, "eval", "pilot_human_labels.csv"))
    ap.add_argument("--width", type=int, default=min(100, shutil.get_terminal_size((100, 40)).columns - 2))
    args = ap.parse_args()

    rows = read_csv(args.sheet)
    for c in BLIND_COLUMNS:
        if c not in rows[0]:
            sys.exit(f"{args.sheet}: missing column {c!r}; expected {BLIND_COLUMNS}")
    total = len(rows)

    def save():
        write_csv(args.sheet, rows, BLIND_COLUMNS)

    idx = next((i for i, r in enumerate(rows) if not r.get("your_label")), total)
    done = sum(1 for r in rows if r.get("your_label"))
    print(f"{args.sheet}: {done}/{total} labeled; starting at item {min(idx + 1, total)}")

    while idx < total:
        row = rows[idx]
        show(row, idx, total, args.width)
        k = getkey().lower()
        if k in ("q", "\x03"):
            print("\nquit; progress saved")
            break
        if k == "b":
            if idx > 0:
                idx -= 1
            continue
        if k == "\r" and row.get("your_label"):          # Enter on an already-labeled item keeps it
            idx += 1
            continue
        if k not in KEYS:
            continue
        label = KEYS[k]
        print(label)
        side = ""
        if label == "Exception":
            side = ask_side()
            if side is None:
                print("\nquit; progress saved")
                break
        note = ask_note(row.get("note", ""))
        row["your_label"], row["narrower_side"], row["note"] = label, side, note
        save()
        idx += 1

    done = sum(1 for r in rows if r.get("your_label"))
    save()
    print(f"\n{done}/{total} labeled; saved to {args.sheet}")
    if done == total:
        print("Sheet complete.")


if __name__ == "__main__":
    main()
