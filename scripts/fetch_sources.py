#!/usr/bin/env python
"""Fetch every distinct source URL referenced by the premise-check CSVs and
save a local copy under data/raw/ with a manifest.

Rerunnable: each run overwrites the saved copies and rewrites the manifest.

    python scripts/fetch_sources.py
    python scripts/fetch_sources.py --csv data/provisions_to_fill.csv --force-playwright

Per URL the script saves:
    data/raw/<slug>.html   raw or rendered HTML        (HTML sources)
    data/raw/<slug>.pdf    the PDF bytes               (PDF sources)
    data/raw/<slug>.txt    extracted plain text, one block per line

Fetch methods (recorded in the manifest):
    requests            plain HTTP GET, text extracted with BeautifulSoup
    playwright          Chromium-rendered DOM, text extracted with BeautifulSoup
    requests+pypdf      PDF downloaded with requests, text extracted with pypdf

Pages on www.mybobs.com render client-side, so they always go through
Playwright. Other HTML pages are fetched with requests first and fall back
to Playwright when the extracted text is suspiciously short.

The manifest is data/raw/manifest.json: url, slug, retrieved_at_utc, sha256 of
the saved raw file and of the text file, fetch_method, files, text_chars.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSVS = [
    os.path.join(ROOT, "data", "provisions_to_fill.csv"),
    os.path.join(ROOT, "data", "premise_pairs.csv"),
]
RAW_DIR = os.path.join(ROOT, "data", "raw")
MANIFEST = os.path.join(RAW_DIR, "manifest.json")
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
)
MIN_TEXT_CHARS = 1500  # below this a requests fetch is treated as an empty shell
PLAYWRIGHT_HOSTS = ("www.mybobs.com", "mybobs.com")
DROP_TAGS = ("script", "style", "noscript", "svg", "iframe", "template")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def slug_for(url):
    p = urlparse(url)
    path = p.path.rstrip("/")
    name = os.path.basename(path) or "index"
    name = re.sub(r"\.(pdf|html?)$", "", name, flags=re.I)
    host = p.netloc.replace("www.", "").split(".")[0]
    s = f"{host}_{name}"
    if p.fragment:
        s += f"_{p.fragment}"
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()


def html_to_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(DROP_TAGS):
        t.decompose()
    text = soup.get_text("\n")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t ]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines) + "\n"


# Alternate hosts serving the same path when the listed host is unavailable.
HOST_FALLBACKS = {
    "green-gateway.uhcprovider.com": "www.uhcprovider.com",
}


def fetch_requests(url, timeout=60):
    """GET url; on an HTTP error, retry once on a known fallback host.

    Returns (content, content_type, url_actually_fetched).
    """
    candidates = [url]
    host = urlparse(url).netloc.lower()
    if host in HOST_FALLBACKS:
        candidates.append(url.replace(host, HOST_FALLBACKS[host], 1))
    last_err = None
    for u in candidates:
        try:
            r = requests.get(u, headers={"User-Agent": UA}, timeout=timeout)
            r.raise_for_status()
            return r.content, r.headers.get("content-type", ""), u
        except requests.RequestException as e:
            last_err = e
            if u != candidates[-1]:
                print(f"  {u} failed ({e.__class__.__name__}); trying fallback host")
    raise last_err


def fetch_playwright(url, wait_ms=3000):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(user_agent=UA, viewport={"width": 1280, "height": 2000})
        page.goto(url, wait_until="domcontentloaded", timeout=90000)
        try:
            page.wait_for_load_state("networkidle", timeout=30000)
        except Exception:
            pass
        # Scroll so lazy sections mount, then let the DOM settle.
        for _ in range(8):
            page.mouse.wheel(0, 2000)
            page.wait_for_timeout(300)
        page.wait_for_timeout(wait_ms)
        html = page.content()
        browser.close()
    return html.encode("utf-8")


def pdf_to_text(pdf_bytes):
    try:
        import pdfplumber

        parts = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                parts.append(f"\n=== page {i} ===\n")
                parts.append(page.extract_text() or "")
        return "".join(parts), "pdfplumber"
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        parts = []
        for i, page in enumerate(reader.pages, 1):
            parts.append(f"\n=== page {i} ===\n")
            parts.append(page.extract_text() or "")
        return "".join(parts), "pypdf"


def collect_urls(csv_paths):
    urls = []
    for path in csv_paths:
        if not os.path.exists(path):
            print(f"note: {path} not found, skipping", file=sys.stderr)
            continue
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if "url" not in (reader.fieldnames or []):
                print(f"note: {path} has no url column, skipping", file=sys.stderr)
                continue
            for row in reader:
                u = (row.get("url") or "").strip()
                if u and u not in urls:
                    urls.append(u)
    return urls


def fetch_one(url, force_playwright):
    slug = slug_for(url)
    entry = {
        "url": url,
        "slug": slug,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fetch_method": None,
        "files": {},
        "sha256_raw": None,
        "sha256_text": None,
        "text_chars": 0,
        "note": "",
    }
    host = urlparse(url).netloc.lower()
    is_pdf = url.lower().split("?")[0].endswith(".pdf")

    if is_pdf:
        raw, ctype, fetched_url = fetch_requests(url)
        if b"%PDF" not in raw[:1024]:
            raise RuntimeError(f"{url}: response is not a PDF (content-type {ctype})")
        text, extractor = pdf_to_text(raw)
        raw_path = os.path.join(RAW_DIR, slug + ".pdf")
        entry["fetch_method"] = f"requests+{extractor}"
        if fetched_url != url:
            entry["fetched_url"] = fetched_url
            entry["note"] = f"listed host unavailable; same path fetched from {urlparse(fetched_url).netloc}"
    else:
        method = None
        raw = None
        if not force_playwright and host not in PLAYWRIGHT_HOSTS:
            try:
                raw, _, fetched_url = fetch_requests(url)
                if fetched_url != url:
                    entry["fetched_url"] = fetched_url
                text = html_to_text(raw.decode("utf-8", errors="replace"))
                if len(text) >= MIN_TEXT_CHARS:
                    method = "requests"
                else:
                    entry["note"] = (
                        f"requests returned only {len(text)} chars of text; "
                        "fell back to playwright"
                    )
            except requests.RequestException as e:
                entry["note"] = f"requests failed ({e.__class__.__name__}); fell back to playwright"
        if method is None:
            raw = fetch_playwright(url)
            text = html_to_text(raw.decode("utf-8", errors="replace"))
            method = "playwright"
            if host in PLAYWRIGHT_HOSTS and not entry["note"]:
                entry["note"] = "client-side rendered site; playwright used directly"
        raw_path = os.path.join(RAW_DIR, slug + ".html")
        entry["fetch_method"] = method

    text_path = os.path.join(RAW_DIR, slug + ".txt")
    with open(raw_path, "wb") as f:
        f.write(raw)
    with open(text_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    entry["files"] = {
        "raw": os.path.relpath(raw_path, ROOT).replace("\\", "/"),
        "text": os.path.relpath(text_path, ROOT).replace("\\", "/"),
    }
    entry["sha256_raw"] = sha256_bytes(raw)
    entry["sha256_text"] = sha256_bytes(text.encode("utf-8"))
    entry["text_chars"] = len(text)
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", default=DEFAULT_CSVS, help="CSV files with a url column")
    ap.add_argument("--url", nargs="*", default=[], help="extra URLs to fetch")
    ap.add_argument("--only", nargs="*", default=[], help="fetch only URLs containing these substrings")
    ap.add_argument("--force-playwright", action="store_true", help="render every HTML page with Chromium")
    ap.add_argument(
        "--substitute", nargs="*", default=[], metavar="LISTED_URL=ACTUAL_URL",
        help="record that the provision text for LISTED_URL was taken from ACTUAL_URL "
             "(both must be in the manifest); e.g. a JS page that renders empty and the "
             "help article that carries the same provision",
    )
    args = ap.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    urls = collect_urls(args.csv) + [u for u in args.url if u]
    if args.only:
        urls = [u for u in urls if any(s in u for s in args.only)]
    if not urls and not args.substitute:
        sys.exit("no URLs to fetch")

    # Keep earlier manifest entries for URLs not refetched this run.
    manifest = {"generated_at_utc": None, "sources": []}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            manifest = json.load(f)
    by_url = {e["url"]: e for e in manifest.get("sources", [])}

    failures = []
    for url in urls:
        print(f"fetching {url}")
        try:
            entry = fetch_one(url, args.force_playwright)
            by_url[url] = entry
            print(f"  -> {entry['fetch_method']}  {entry['text_chars']} chars  {entry['files']['text']}")
            if entry["note"]:
                print(f"     note: {entry['note']}")
        except Exception as e:
            failures.append((url, f"{e.__class__.__name__}: {e}"))
            print(f"  !! failed: {e.__class__.__name__}: {e}")
        time.sleep(1.0)

    for spec in args.substitute:
        listed, _, actual = spec.partition("=")
        if listed not in by_url or actual not in by_url:
            sys.exit(f"--substitute: both URLs must already be in the manifest: {spec}")
        by_url[listed]["substituted_by"] = actual
        by_url[listed]["note"] = (
            by_url[listed].get("note", "") + "; " if by_url[listed].get("note") else ""
        ) + f"provision text taken from {actual} (this page rendered without the provision text)"
        by_url[actual].setdefault("substitute_for", [])
        if listed not in by_url[actual]["substitute_for"]:
            by_url[actual]["substitute_for"].append(listed)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": [by_url[u] for u in sorted(by_url)],
    }
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"\nwrote {os.path.relpath(MANIFEST, ROOT)} with {len(manifest['sources'])} sources")
    if failures:
        print("\nFAILED:")
        for url, err in failures:
            print(f"  {url}\n    {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
