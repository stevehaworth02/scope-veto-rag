#!/usr/bin/env python
"""Select the out-of-domain UHC policies by the fixed rule in pre-registration
section 2.3, so that nobody reads a candidate policy before it is chosen.

    python scripts/select_ood.py --seed 20261023            # runs the selection
    python scripts/select_ood.py --list-only                # candidates + titles, no downloads

The script prints ONLY policy ids, titles, and keep/drop decisions. It never
prints policy text. Downloaded candidate PDFs go to data/raw/ood_candidates/
(gitignored); the selection record goes to data/ood/selection.json.

Candidate listing source (rule 1):
    https://www.uhcprovider.com/en/policies-protocols/commercial-policies/commercial-medical-drug-policies.html
    Every <a href> on that page that points to a PDF under
    /content/dam/provider/docs/public/policies/comm-medical-drug/ and whose link
    text contains "Medical Policy" is a candidate (this excludes drug policies,
    coverage determination guidelines, update bulletins and the bulletin archive).
    MP.004.32 (breast-reduction-surgery.pdf) is excluded.

Keep rule (rule 2): the Benefit Considerations section of the PDF contains the
word "exclusion" or "exclusions" together with at least one of "except", "may allow",
"will cover", "covered when" (case-insensitive, word-boundary matches).
The Benefit Considerations section is the text from the line "Benefit
Considerations" to the next line that is one of the known UHC section
headings (SECTION_HEADINGS below).

Rule 3: shuffle the kept list with the recorded seed; policies are used in
that order until annotation yields at least 20 exception items.
"""
import argparse
import hashlib
import io
import json
import os
import re
import random
import sys
import time
from datetime import date, datetime, timezone

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_URL = "https://www.uhcprovider.com/en/policies-protocols/commercial-policies/commercial-medical-drug-policies.html"
PDF_PATH_PREFIX = "/content/dam/provider/docs/public/policies/comm-medical-drug/"
EXCLUDED_FILES = {"breast-reduction-surgery.pdf"}      # MP.004.32, inspected in the pilot
CAND_DIR = os.path.join(ROOT, "data", "raw", "ood_candidates")
OUT = os.path.join(ROOT, "data", "ood", "selection.json")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) scope-veto-rag research fetcher"
PAUSE = 2.0

SECTION_HEADINGS = (
    "Coverage Rationale", "Applicable Codes", "Description of Services", "Clinical Evidence",
    "U.S. Food and Drug Administration", "References", "Policy History/Revision Information",
    "Policy History", "Instructions for Use", "Definitions", "Documentation Requirements",
    "Medical Records Documentation Used for Reviews", "Related Commercial", "Community Plan Policy",
    "Medicare Advantage", "Benefit Considerations",
)
KEYWORD_A = re.compile(r"\bexclusions?\b", re.I)   # "exclusion" or "exclusions"
KEYWORDS_B = [re.compile(p, re.I) for p in (r"\bexcept\b", r"\bmay allow\b", r"\bwill cover\b", r"\bcovered when\b")]


def list_candidates():
    r = requests.get(INDEX_URL, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    cands = {}
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href.lower().endswith(".pdf") or PDF_PATH_PREFIX not in href:
            continue
        title = " ".join(a.get_text(" ").split())
        if "Medical Policy" not in title:
            continue
        fname = href.split("/")[-1]
        if fname in EXCLUDED_FILES:
            continue
        url = href if href.startswith("http") else "https://www.uhcprovider.com" + href
        cands[fname] = {"policy_id": fname[:-4], "title": title, "url": url}
    return [cands[k] for k in sorted(cands)]


def section_text(text, heading):
    """Text from the line equal to `heading` to the next known section heading."""
    lines = [l.strip() for l in text.splitlines()]
    out, inside = [], False
    for l in lines:
        if not inside:
            if l == heading:
                inside = True
            continue
        if l in SECTION_HEADINGS and l != heading:
            break
        out.append(l)
    return "\n".join(out)


def benefit_considerations(text):
    return section_text(text, "Benefit Considerations")


def keep_decision(pdf_bytes):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    bc = benefit_considerations(text)
    if not bc.strip():
        return False, "no Benefit Considerations section found"
    has_a = bool(KEYWORD_A.search(bc))
    hits_b = [p.pattern for p in KEYWORDS_B if p.search(bc)]
    keep = has_a and bool(hits_b)
    reason = f"exclusion={'yes' if has_a else 'no'}; secondary={','.join(hits_b) or 'none'}"
    return keep, reason


def cmd_fallback(args):
    """Pre-registered fallback (2.3): if the kept policies yield fewer than 20 exception items, apply the
    same keyword rule to the Coverage Rationale section of the remaining candidates, in the same seeded
    order, and append policies to the used list until 20 or the list runs out. Reads the recorded
    selection, never re-downloads a PDF that is already saved, prints only ids and decisions."""
    with open(OUT, encoding="utf-8") as f:
        record = json.load(f)
    rng = random.Random(record["seed"])
    remaining = [d["policy_id"] for d in record["decisions"] if not d["keep"]]
    rng.shuffle(remaining)
    by_id = {d["policy_id"]: d for d in record["decisions"]}
    fallback = []
    for pid in remaining:
        path = os.path.join(CAND_DIR, pid + ".pdf")
        if not os.path.exists(path):
            fallback.append({"policy_id": pid, "keep": False, "reason": "pdf not saved"})
            continue
        with open(path, "rb") as f:
            pdf = f.read()
        reader = PdfReader(io.BytesIO(pdf))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        section = section_text(text, "Coverage Rationale")
        if not section.strip():
            keep, reason = False, "no Coverage Rationale section found"
        else:
            has_a = bool(KEYWORD_A.search(section))
            hits_b = [p.pattern for p in KEYWORDS_B if p.search(section)]
            keep, reason = has_a and bool(hits_b), f"exclusion={'yes' if has_a else 'no'}; secondary={','.join(hits_b) or 'none'}"
        fallback.append({"policy_id": pid, "title": by_id[pid]["title"], "keep": keep, "reason": reason})
        print(f"  {'KEEP' if keep else 'drop'}  {pid:<50} {by_id[pid]['title'][:70]}")
    kept = [d["policy_id"] for d in fallback if d["keep"]]
    record["fallback"] = {"section": "Coverage Rationale", "rule": record["keep_rule"], "seed": record["seed"],
                          "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "decisions": fallback, "kept_in_seeded_order": kept}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    print(f"\nFallback kept {len(kept)}/{len(fallback)} (Coverage Rationale rule), in seeded order:")
    for i, pid in enumerate(kept, 1):
        print(f"  {i:>3}. {pid}")
    print(f"wrote {os.path.relpath(OUT, ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, help="shuffle seed (recorded); required unless --list-only")
    ap.add_argument("--list-only", action="store_true", help="print candidates and stop; no downloads")
    ap.add_argument("--fallback", action="store_true",
                    help="apply the keyword rule to the Coverage Rationale section of the remaining candidates "
                         "(pre-registered fallback; run only after the kept policies are annotated)")
    args = ap.parse_args()
    if args.fallback:
        cmd_fallback(args)
        return
    if not args.list_only and args.seed is None:
        sys.exit("--seed is required to run the selection (or use --list-only)")

    cands = list_candidates()
    print(f"Candidate listing: {INDEX_URL}")
    print(f"Candidates (Medical Policy PDFs, excluding MP.004.32): {len(cands)}")
    if args.list_only:
        for c in cands:
            print(f"  {c['policy_id']:<50} {c['title']}")
        return

    os.makedirs(CAND_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    decisions = []
    for c in cands:
        path = os.path.join(CAND_DIR, c["policy_id"] + ".pdf")
        try:
            if os.path.exists(path):
                with open(path, "rb") as f:
                    pdf = f.read()
            else:
                r = requests.get(c["url"], headers={"User-Agent": UA}, timeout=120)
                r.raise_for_status()
                pdf = r.content
                with open(path, "wb") as f:
                    f.write(pdf)
                time.sleep(PAUSE)
            keep, reason = keep_decision(pdf)
            decisions.append({**c, "sha256": hashlib.sha256(pdf).hexdigest(), "keep": keep, "reason": reason})
            print(f"  {'KEEP' if keep else 'drop'}  {c['policy_id']:<50} {c['title'][:70]}")
        except Exception as e:
            decisions.append({**c, "keep": False, "reason": f"error: {e.__class__.__name__}"})
            print(f"  ERR   {c['policy_id']:<50} {e.__class__.__name__}")

    kept = [d for d in decisions if d["keep"]]
    rng = random.Random(args.seed)
    order = [d["policy_id"] for d in kept]
    rng.shuffle(order)
    record = {
        "selection_date": date.today().isoformat(),
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "candidate_listing_url": INDEX_URL,
        "n_candidates": len(cands),
        "n_kept": len(kept),
        "keep_rule": "Benefit Considerations contains 'exclusion' or 'exclusions' and one of: except, may allow, will cover, covered when (case-insensitive, word boundaries)",
        "decisions": decisions,
        "kept_shuffled_order": order,
        "used": [],   # filled in as policies are annotated, in order
    }
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    print(f"\nKept {len(kept)}/{len(cands)}. Shuffled order (seed {args.seed}):")
    for i, pid in enumerate(order, 1):
        print(f"  {i:>3}. {pid}")
    print(f"wrote {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
