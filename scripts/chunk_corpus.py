#!/usr/bin/env python
"""Mechanical chunking of the in-domain sources (pre-registration section 2.2).

    python scripts/chunk_corpus.py
    python scripts/chunk_corpus.py --pairs data/premise_pairs_verbatim.csv   # same-chunk statistic

Rule (no human judgment anywhere):
  1. Split at the document's own provision boundaries: headings, bullets,
     numbered items, table rows, and paragraphs (HTML structure of the saved page).
  2. Split each provision into sentences with pysbd (pinned version recorded
     in the manifest), English, clean=False.
  3. Every chunk carries its nearest heading path as "Heading: text". A heading
     gets a trailing colon unless it already has one; pieces are joined by one
     space. A multi-column table row is rendered as "col: cell; col: cell".
  4. Clauses inside one sentence stay together.

What counts as a heading (mechanical, by markup and shape only):
  * h1-h6 elements;
  * a <p> whose only content is a <strong>/<b> element (bold-only line);
  * a block whose text is at most MAX_HEADING_CHARS characters, has no
    sentence-ending punctuation, and (ends with ":" or has no terminal
    punctuation at all);
  * a longer block that ends with ":" is a lead-in and becomes a heading for the
    blocks that follow it, nested under the current heading; when the block
    right after the lead-in is a list or a table, the lead-in heads that list
    or table only (a footnote or paragraph after it is not under the lead-in);
  * a block that starts with a bold run ending in ":" has an inline heading
    that applies to that block only;
  * the segment before a <br> inside a <p> is a heading for the segments after
    it when it has the heading shape above;
  * a list item whose own text (excluding nested lists) has the heading shape
    is a heading for its nested items;
  * a leaf container (<div>, <a>, <span>) whose class attribute contains
    "header", "heading" or "title" is a section heading (accordion headers);
  * text mode (pypdf output): a line that starts with a bullet, a symbol, or a
    private-use glyph (PDF bullets and cross-reference arrows) is a bullet line,
    its own provision, never a heading.

Outputs (data/corpus/ is gitignored except manifest.json):
  data/corpus/chunks.jsonl       sentence-level chunks (the condition the filter sees)
  data/corpus/provisions.jsonl   provision-level chunks (step 1 only, for the statistic)
  data/corpus/manifest.json      splitter name+version, per-document source hashes,
                                 and every chunk/provision id with its sha256
  data/corpus/stats.json         counts, and the same-chunk statistic for the pilot pairs
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import OrderedDict

from bs4 import BeautifulSoup, NavigableString, Tag
import pysbd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT_DIR = os.path.join(ROOT, "data", "corpus")
SRC_MANIFEST = os.path.join(RAW, "manifest.json")

MAX_HEADING_CHARS = 70
STOP_MARKERS = ("Was this article helpful", "Related articles")
# a leaf <div>/<a>/<span> whose class names it a header or title (e.g. accordion headers) is a heading
HEADER_CLASS_RE = re.compile(r"(^|[\s-])(header|heading|title)([\s-]|$)", re.I)
BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table", "ul", "ol", "div", "section", "article"}

# in-domain documents: doc id -> (saved html, root selectors tried in order)
# Walmart's policies page holds every policy; only the #return-policy section is the source,
# so a snapshot without that section (the 2019 capture) is skipped rather than widened.
DOCUMENTS = OrderedDict([
    ("walmart_return_policy", ("corporate_policies_return_policy.html", ["#return-policy"])),
    ("bobs_help_returns", ("help_returns_exchanges.html", ["article"])),
    ("bobs_help_warranty", ("help_standard_warranty_coverage.html", ["article"])),
    ("bobs_help_faq", ("help_frequently_asked_questions_returns_exchanges_and_warranties.html", ["article"])),
    ("bobs_standard_warranty", ("mybobs_standard_warranty.html", ["main", "article", "body"])),
    ("bobs_terms_of_sale", ("mybobs_terms_of_sale.html", ["main", "article", "body"])),
])
# archived snapshot slug (fetch_archives.py) -> doc id
ARCHIVE_SLUGS = {
    "corporate_policies_return_policy": "walmart_return_policy",
    "mybobs_standard_warranty": "bobs_standard_warranty",
    "mybobs_terms_of_sale": "bobs_terms_of_sale",
}
ARCHIVE_MANIFEST = os.path.join(RAW, "archive", "manifest.json")
# pilot-only text document (OOD policy inspected in the pilot; never in the eval corpus)
PILOT_TEXT_DOCS = OrderedDict([
    ("uhc_mp_004_32", "green_gateway_breast_reduction_surgery.txt"),
])
PDF_NOISE = re.compile(r"^(=== page \d+ ===|.*Page \d+ of \d+|UnitedHealthcare .* Medical Policy Effective .*|"
                       r"Proprietary Information of UnitedHealthcare.*|.*\.{5,}.*\d+\s*)$")

SEG = pysbd.Segmenter(language="en", clean=False)


def norm(s):
    return " ".join(s.split())


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def heading_shape(text):
    t = norm(text)
    if not t or len(t) > MAX_HEADING_CHARS:
        return False
    if t.startswith("("):            # a parenthetical note, not a heading
        return False
    if re.search(r"[.!?]['\"”’)]*$", t):
        return False
    if re.search(r"[.!?] ", t):
        return False
    return True


# heading levels: h1-h6 -> 1-6; bold-only or heading-shaped <p> -> 7;
# lead-in (long, ends with ':') or <br>-split sub-heading -> 8; list-item headings -> 9 + depth
LEVEL_SECTION, LEVEL_SUB, LEVEL_LIST = 7, 8, 9


def is_leadin(text):
    t = norm(text)
    return t.endswith(":") and len(t) > MAX_HEADING_CHARS


def with_colon(h):
    h = norm(h)
    return h if h.endswith(":") else h + ":"


def own_text(el, skip=("ul", "ol", "table")):
    """Text of el excluding nested list/table descendants; <br> -> newline."""
    parts = []

    def walk(node):
        for c in node.children:
            if isinstance(c, NavigableString):
                parts.append(str(c))
            elif isinstance(c, Tag):
                if c.name in skip:
                    continue
                if c.name == "br":
                    parts.append("\n")
                else:
                    walk(c)
    walk(el)
    return "".join(parts)


def bold_only(p):
    kids = [c for c in p.children if not (isinstance(c, NavigableString) and not c.strip())]
    return len(kids) == 1 and isinstance(kids[0], Tag) and kids[0].name in ("strong", "b")


def inline_heading(p):
    """('Heading:', rest_text) if the block starts with a bold run ending in ':'."""
    kids = [c for c in p.children if not (isinstance(c, NavigableString) and not c.strip())]
    if kids and isinstance(kids[0], Tag) and kids[0].name in ("strong", "b"):
        h = norm(kids[0].get_text(" "))
        rest = norm(own_text(p))
        if h.endswith(":") and rest.startswith(h) and len(rest) > len(h):
            return h, rest[len(h):].strip()
    return None


class Walker:
    def __init__(self, doc):
        self.doc = doc
        self.provisions = []      # dicts: heading_path(list), text
        self.stack = []           # (level, heading)
        self.list_depth = 0
        self.leadin_armed = False  # a lead-in was just set and no block has followed it yet

    def set_heading(self, level, heading, leadin=False):
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, with_colon(heading)))
        self.leadin_armed = leadin

    def path(self):
        return [h for _, h in self.stack]

    def end_leadin(self, armed):
        """A lead-in that was directly followed by a list or table heads that list or table only."""
        if armed:
            while self.stack and self.stack[-1][0] >= LEVEL_SUB:
                self.stack.pop()
        self.leadin_armed = False

    def add(self, text, extra=None):
        t = norm(text)
        if not t:
            return
        self.leadin_armed = False
        self.provisions.append({"heading_path": self.path() + ([with_colon(extra)] if extra else []), "text": t})

    def block_text_segments(self, el):
        return [s for s in own_text(el).split("\n") if norm(s)]

    def handle_text_block(self, el, allow_heading=True):
        """A <p>, leaf <div>, or <li> own text. Decides heading vs provision.

        allow_heading=False (list items, table cells): the block is always a
        provision, except that a <br>-split first segment may still head the
        segments that follow it inside the same block.
        """
        if allow_heading and bold_only(el) and heading_shape(el.get_text(" ")):
            self.set_heading(LEVEL_SECTION, el.get_text(" "))
            return
        ih = inline_heading(el)
        if ih:
            self.add(ih[1], extra=ih[0])
            return
        segs = self.block_text_segments(el)
        if not segs:
            return
        if len(segs) == 1:
            t = segs[0]
            if allow_heading and heading_shape(t):
                self.set_heading(LEVEL_SECTION, t)
            elif allow_heading and is_leadin(t):
                self.set_heading(LEVEL_SUB, t, leadin=True)
            else:
                self.add(t)
            return
        # <br>-separated segments: a heading-shaped first segment heads the rest
        first = segs[0]
        if heading_shape(first) or is_leadin(first):
            self.set_heading(LEVEL_SUB, first)
            for s in segs[1:]:
                self.add(s)
        else:
            for s in segs:
                self.add(s)

    def walk(self, el):
        for child in el.children:
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag):
                continue
            txt = norm(child.get_text(" "))
            if any(txt.startswith(m) for m in STOP_MARKERS):
                return "stop"
            name = child.name
            if name in ("script", "style", "nav", "footer", "header", "noscript", "svg"):
                continue
            if re.fullmatch(r"h[1-6]", name):
                self.set_heading(int(name[1]), child.get_text(" "))
            elif name == "p":
                self.handle_text_block(child)
            elif name in ("ul", "ol"):
                armed = self.leadin_armed
                if self.walk_list(child) == "stop":
                    return "stop"
                self.end_leadin(armed)
            elif name == "table":
                armed = self.leadin_armed
                self.handle_table(child)
                self.end_leadin(armed)
            elif name in ("div", "section", "article", "main", "span", "blockquote", "center", "a"):
                classes = " ".join(child.get("class") or [])
                if not child.find(list(BLOCK_TAGS)):
                    # leaf container: a header/title-classed one is a section heading by markup
                    # (accordion headers); any other leaf is a text block
                    if HEADER_CLASS_RE.search(classes) and txt:
                        self.set_heading(LEVEL_SECTION, own_text(child, skip=("span", "svg", "ul", "ol", "table")))
                    elif txt:
                        self.handle_text_block(child)
                elif self.walk(child) == "stop":
                    return "stop"
            elif name == "br":
                continue
            else:
                # unknown element at block position: descend if it holds blocks, else treat as text
                if child.find(list(BLOCK_TAGS)):
                    if self.walk(child) == "stop":
                        return "stop"
                elif txt:
                    self.handle_text_block(child)
        return None

    def walk_list(self, lst):
        self.list_depth += 1
        level = LEVEL_LIST + self.list_depth
        try:
            for li in lst.find_all("li", recursive=False):
                own = norm(own_text(li))
                nested = li.find_all(["ul", "ol"], recursive=False)
                if nested and (heading_shape(own) or is_leadin(own)):
                    self.set_heading(level, own)
                    for n in nested:
                        if self.walk_list(n) == "stop":
                            return "stop"
                    while self.stack and self.stack[-1][0] >= level:
                        self.stack.pop()
                else:
                    if own:
                        self.handle_text_block(li, allow_heading=False)
                    for n in nested:
                        if self.walk_list(n) == "stop":
                            return "stop"
        finally:
            self.list_depth -= 1
        return None

    def handle_table(self, table):
        rows = table.find_all("tr")
        if not rows:
            return
        # Header rule (no human judgment): the first row is a header when it uses <th>, or when the
        # table has at least three columns and every first-row cell has the heading shape. A table
        # with two columns and no <th> is a grid list: every cell is its own provision.
        header = None
        first_cells = rows[0].find_all(["th", "td"])
        ncols = max(len(r.find_all(["td", "th"])) for r in rows)
        if rows[0].find("th") or (ncols >= 3 and len(first_cells) == ncols
                                  and all(heading_shape(norm(c.get_text(" "))) for c in first_cells)):
            header = [norm(c.get_text(" ")) for c in first_cells]
            rows = rows[1:]
        grid_list = header is None and ncols <= 2
        for tr in rows:
            cells = [norm(c.get_text(" ")) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c]
            if not cells:
                continue
            if header and len(cells) == len(header) and len(cells) > 1:
                self.add("; ".join(f"{with_colon(h)} {c}" for h, c in zip(header, cells)))
            elif grid_list or len(cells) == 1:
                for c in cells:
                    self.add(c)
            else:
                self.add(" | ".join(cells))


def chunk_html(doc, path, root_sels):
    """Provisions of one saved HTML page; (provisions, sha256 of html, selector used)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        html = f.read()
    soup = BeautifulSoup(html, "html.parser")
    root, used = None, None
    for sel in root_sels:
        matches = soup.select(sel)
        if matches:
            # several matches (e.g. a menu <article> and the content <article>): take the one with most text
            root = max(matches, key=lambda m: len(m.get_text(" ")))
            used = sel
            break
    if root is None:
        return None, sha(html), None
    w = Walker(doc)
    w.walk(root)
    return w.provisions, sha(html), used


def is_bullet_line(s):
    """Text mode: a line that starts with a bullet/dash marker, a symbol (Unicode category So), or a
    private-use glyph (category Co; PDF bullets and cross-reference arrows such as U+F0DC)."""
    if not s:
        return False
    if s.startswith(("•", "- ", "◦", "▪")):
        return True
    return unicodedata.category(s[0]) in ("So", "Co")


def strip_bullet(s):
    i = 0
    while i < len(s) and (s[i] in "•-◦▪ " or unicodedata.category(s[i]) in ("So", "Co")):
        i += 1
    return s[i:].strip()


def chunk_text_file(doc, path):
    """Provisions of a plain-text document (pypdf output), by the same shape rules:
    blank lines bound paragraphs, a one-line heading-shaped paragraph is a heading,
    bullet lines are their own provisions, page headers/footers and TOC lines are dropped."""
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    w = Walker(doc)
    para = []

    def flush():
        if not para:
            return
        text = norm(" ".join(para))
        if len(para) == 1 and heading_shape(text):
            w.set_heading(LEVEL_SECTION, text)
        elif is_leadin(text):
            w.set_heading(LEVEL_SUB, text)
        else:
            w.add(text)
        para.clear()

    for line in raw.splitlines():
        s = line.strip()
        if not s:
            flush()
            continue
        if PDF_NOISE.match(s):
            continue
        if is_bullet_line(s):
            flush()
            w.add(strip_bullet(s))      # a bullet line is always a provision, never a heading
            continue
        para.append(s)
    flush()
    return w.provisions, sha(raw)


def emit(doc, provs, html_file, url, chunks, provisions, extra=None):
    """Append sentence chunks and provision chunks for one document; returns chunk count."""
    n = 0
    for pi, p in enumerate(provs):
        heading = norm(" ".join(p["heading_path"]))
        ptext = norm(heading + " " + p["text"]) if heading else norm(p["text"])
        pid = f"{doc}:p{pi:04d}:{sha(ptext)[:12]}"
        prec = {"id": pid, "doc": doc, "provision_index": pi, "heading_path": p["heading_path"],
                "text": p["text"], "chunk_text": ptext, "sha256": sha(ptext),
                "source_file": html_file, "source_url": url}
        if extra:
            prec.update(extra)
        provisions.append(prec)
        sentences = [norm(s) for s in SEG.segment(p["text"]) if norm(s)]
        for si, s in enumerate(sentences):
            ctext = norm(heading + " " + s) if heading else s
            cid = f"{doc}:p{pi:04d}:s{si:02d}:{sha(ctext)[:12]}"
            crec = {"id": cid, "doc": doc, "provision_index": pi, "sentence_index": si,
                    "n_sentences_in_provision": len(sentences), "heading_path": p["heading_path"],
                    "text": s, "chunk_text": ctext, "provision_id": pid, "sha256": sha(ctext),
                    "source_file": html_file, "source_url": url}
            if extra:
                crec.update(extra)
            chunks.append(crec)
            n += 1
    return n


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=os.path.join(ROOT, "data", "premise_pairs_verbatim.csv"),
                    help="pilot pairs with verbatim text, for the same-chunk statistic")
    ap.add_argument("--review", default=os.path.join(ROOT, "data", "provisions_review.csv"),
                    help="provision pieces (to match sides by their body text)")
    args = ap.parse_args()

    with open(SRC_MANIFEST, encoding="utf-8") as f:
        src = {s["files"]["raw"].split("/")[-1]: s for s in json.load(f)["sources"]}

    os.makedirs(OUT_DIR, exist_ok=True)
    chunks, provisions, manifest_docs = [], [], []
    for doc, (html_file, root_sels) in DOCUMENTS.items():
        provs, html_sha, used = chunk_html(doc, os.path.join(RAW, html_file), root_sels)
        if provs is None:
            sys.exit(f"{doc}: none of the root selectors {root_sels} found in {html_file}")
        n_chunks = emit(doc, provs, f"data/raw/{html_file}", src.get(html_file, {}).get("url", ""), chunks, provisions)
        manifest_docs.append({"doc": doc, "source_file": f"data/raw/{html_file}", "root_selector": used,
                              "source_html_sha256": html_sha,
                              "source_manifest_sha256_raw": src.get(html_file, {}).get("sha256_raw"),
                              "n_provisions": len(provs), "n_chunks": n_chunks})
        print(f"{doc:<26} {len(provs):>4} provisions  {n_chunks:>4} sentence chunks")

    write_jsonl(os.path.join(OUT_DIR, "chunks.jsonl"), chunks)
    write_jsonl(os.path.join(OUT_DIR, "provisions.jsonl"), provisions)

    # ---- archived snapshots (section 3.3): same rule, doc id <doc>@<year> ----------
    arch_chunks, arch_provs, arch_docs = [], [], []
    if os.path.exists(ARCHIVE_MANIFEST):
        with open(ARCHIVE_MANIFEST, encoding="utf-8") as f:
            snaps = json.load(f)["snapshots"]
        for s in snaps:
            if s["status"] != "ok" or s["slug"] not in ARCHIVE_SLUGS:
                continue
            base = ARCHIVE_SLUGS[s["slug"]]
            doc = f"{base}@{s['year']}"
            path = os.path.join(ROOT, s["files"]["html"])
            provs, html_sha, used = chunk_html(doc, path, DOCUMENTS[base][1])
            rec = {"doc": doc, "base_doc": base, "year": s["year"], "snapshot_timestamp": s["snapshot_timestamp"],
                   "source_file": s["files"]["html"], "root_selector": used, "source_html_sha256": html_sha}
            if provs is None:
                rec.update(n_provisions=0, n_chunks=0, note="root section not present in this snapshot; skipped")
                print(f"{doc:<26} skipped: none of {DOCUMENTS[base][1]} in snapshot")
            else:
                extra = {"archived": True, "snapshot_year": s["year"], "snapshot_timestamp": s["snapshot_timestamp"]}
                n = emit(doc, provs, s["files"]["html"], s["url"], arch_chunks, arch_provs, extra)
                rec.update(n_provisions=len(provs), n_chunks=n)
                print(f"{doc:<26} {len(provs):>4} provisions  {n:>4} sentence chunks  (root {used})")
            arch_docs.append(rec)
        write_jsonl(os.path.join(OUT_DIR, "archive_chunks.jsonl"), arch_chunks)
        write_jsonl(os.path.join(OUT_DIR, "archive_provisions.jsonl"), arch_provs)

    # ---- pilot-only text documents (never part of the eval corpus) -------------------
    pilot_chunks, pilot_provs = [], []
    for doc, txt_file in PILOT_TEXT_DOCS.items():
        path = os.path.join(RAW, txt_file)
        if not os.path.exists(path):
            continue
        provs, txt_sha = chunk_text_file(doc, path)
        n = emit(doc, provs, f"data/raw/{txt_file}", src.get(txt_file.replace(".txt", ".pdf"), {}).get("url", ""),
                 pilot_chunks, pilot_provs, {"pilot_only": True})
        print(f"{doc:<26} {len(provs):>4} provisions  {n:>4} sentence chunks  (pilot-only, text mode)")
    write_jsonl(os.path.join(OUT_DIR, "pilot_uhc_chunks.jsonl"), pilot_chunks)
    write_jsonl(os.path.join(OUT_DIR, "pilot_uhc_provisions.jsonl"), pilot_provs)

    manifest = {
        "splitter": {"name": "pysbd", "version": pysbd.__version__, "language": "en", "clean": False},
        "heading_format": "Heading: text (trailing colon added unless present; pieces joined by one space; table rows as 'col: cell; col: cell')",
        "max_heading_chars": MAX_HEADING_CHARS,
        "documents": manifest_docs,
        "chunks": [{"id": c["id"], "sha256": c["sha256"]} for c in chunks],
        "provisions": [{"id": p["id"], "sha256": p["sha256"]} for p in provisions],
        "archive_documents": arch_docs,
        "archive_chunks": [{"id": c["id"], "sha256": c["sha256"]} for c in arch_chunks],
        "pilot_only_documents": [{"doc": d, "source_file": f"data/raw/{f_}", "mode": "text"} for d, f_ in PILOT_TEXT_DOCS.items()],
        "pilot_only_chunks": [{"id": c["id"], "sha256": c["sha256"]} for c in pilot_chunks],
    }
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")

    # ---- same-chunk statistic on the pilot pairs ----------------------------
    stats = {"n_chunks": len(chunks), "n_provisions": len(provisions), "pilot_pairs": None}
    if os.path.exists(args.pairs) and os.path.exists(args.review):
        pieces = {}
        with open(args.review, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["kind"] == "source" and r["pieces"]:
                    body = r["pieces"].split(" ||| ")[-1]
                    pieces[norm(r["verbatim"])] = norm(body)
        prov_norm = [(p, norm(p["chunk_text"])) for p in provisions + pilot_provs]
        chunk_norm = [(c, norm(c["chunk_text"])) for c in chunks + pilot_chunks]

        def locate(side_text):
            """(provision ids containing the side, sentence-chunk ids containing it)."""
            key = norm(side_text)
            body = pieces.get(key, key)
            provs = {p["id"] for p, pn in prov_norm if body in pn}
            sents = {c["id"] for c, cn in chunk_norm if body in cn}
            return provs, sents

        rows = []
        with open(args.pairs, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["pair_type"] != "rule_exception":
                    continue
                a, b = r["a_verbatim"].strip(), r["b_verbatim"].strip()
                if not a or not b:
                    rows.append({"pair_id": r["pair_id"], "status": "no verbatim text on both sides"})
                    continue
                pa, sa = locate(a)
                pb, sb = locate(b)
                if not pa or not pb:
                    rows.append({"pair_id": r["pair_id"], "status": "side not found in corpus",
                                 "a_found": bool(pa), "b_found": bool(pb)})
                    continue
                rows.append({"pair_id": r["pair_id"], "status": "located",
                             "same_provision_chunk": bool(pa & pb),
                             "same_sentence_chunk": bool(sa & sb),
                             "a_spans_sentences": not sa, "b_spans_sentences": not sb,
                             "a_provisions": sorted(pa)[:3], "b_provisions": sorted(pb)[:3]})
        located = [x for x in rows if x["status"] == "located"]
        stats["pilot_pairs"] = {
            "pairs_file": os.path.relpath(args.pairs, ROOT).replace("\\", "/"),
            "rule_exception_pairs": len(rows),
            "located_in_corpus": len(located),
            "share_sentence_chunk": sum(x["same_sentence_chunk"] for x in located),
            "share_provision_chunk": sum(x["same_provision_chunk"] for x in located),
            "sides_spanning_several_sentence_chunks": sum(x["a_spans_sentences"] + x["b_spans_sentences"] for x in located),
            "per_pair": rows,
        }
        print(f"\nSame-chunk statistic on pilot rule/exception pairs: {len(located)}/{len(rows)} located; "
              f"{stats['pilot_pairs']['share_sentence_chunk']} share a sentence chunk (section 2.2 rule), "
              f"{stats['pilot_pairs']['share_provision_chunk']} share a provision chunk (step 1 only); "
              f"{stats['pilot_pairs']['sides_spanning_several_sentence_chunks']} sides span several sentence chunks")
        for x in rows:
            if x["status"] != "located":
                print(f"  {x['pair_id']}: {x['status']}" + (f" (a={x.get('a_found')}, b={x.get('b_found')})" if 'a_found' in x else ""))
            elif x["same_provision_chunk"] or x["a_spans_sentences"] or x["b_spans_sentences"]:
                print(f"  {x['pair_id']}: same_provision={x['same_provision_chunk']} same_sentence={x['same_sentence_chunk']} "
                      f"a_spans={x['a_spans_sentences']} b_spans={x['b_spans_sentences']}")
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, indent=1)
        f.write("\n")
    print(f"\nwrote data/corpus/chunks.jsonl ({len(chunks)}), provisions.jsonl ({len(provisions)}), "
          f"archive_chunks.jsonl ({len(arch_chunks)}), pilot_uhc_chunks.jsonl ({len(pilot_chunks)}), manifest.json, stats.json")


if __name__ == "__main__":
    main()
