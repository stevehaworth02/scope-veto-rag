#!/usr/bin/env python
"""Fetch one Wayback Machine snapshot per calendar year (2019-2025) for each
in-domain source page, for the real-contradiction search in section 3.3.

    python scripts/fetch_archives.py                 # all in-domain pages, 2019-2025
    python scripts/fetch_archives.py --years 2023 2024 --only walmart
    python scripts/fetch_archives.py --refresh       # refetch years already saved

For each page and year the script asks the CDX index for every 200 capture in
that year, picks the one closest to January 1, and downloads it with the id_
flag so the saved HTML is the original page without the Wayback toolbar.

Saved under data/raw/archive/ (gitignored except the manifest):
    <slug>_<year>_<timestamp>.html   original page as archived
    <slug>_<year>_<timestamp>.txt    extracted text, same rule as fetch_sources.py
    manifest.json                    one entry per (page, year): url, year,
                                     snapshot timestamp, wayback url, sha256 of
                                     html and text, text_chars, status

Throttling: a fixed pause between requests, and on HTTP 429 or 5xx an
exponential back-off (60 s, 120 s, 240 s, 480 s, 960 s) before retrying.
The script is resumable: entries already marked ok are skipped unless
--refresh is given, and the manifest is rewritten after every page.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlparse, urlencode

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_sources import html_to_text, slug_for  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_MANIFEST = os.path.join(ROOT, "data", "raw", "manifest.json")
ARCHIVE_DIR = os.path.join(ROOT, "data", "raw", "archive")
MANIFEST = os.path.join(ARCHIVE_DIR, "manifest.json")
IN_DOMAIN_HOSTS = ("corporate.walmart.com", "help.mybobs.com", "www.mybobs.com", "mybobs.com")
UA = "scope-veto-rag research fetcher (academic; contact via repo) python-requests"
CDX = "https://web.archive.org/cdx/search/cdx"
PAUSE = 6.0            # seconds between requests
BACKOFFS = [60, 120, 240, 480, 960]


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def get(url, params=None, timeout=90):
    """GET with slow retry on 429 / 5xx / connection errors."""
    for attempt in range(len(BACKOFFS) + 1):
        try:
            r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}", response=r)
            return r
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            if attempt == len(BACKOFFS):
                raise
            wait = BACKOFFS[attempt]
            print(f"    {e.__class__.__name__} {getattr(getattr(e, 'response', None), 'status_code', '')}; "
                  f"sleeping {wait}s before retry {attempt + 1}/{len(BACKOFFS)}", flush=True)
            time.sleep(wait)


def captures_in_year(page_url, year):
    """All 200 captures of page_url in `year`, as (timestamp, original) sorted by time."""
    params = {
        "url": page_url, "from": f"{year}0101", "to": f"{year}1231",
        "output": "json", "filter": "statuscode:200", "fl": "timestamp,original,digest",
        "collapse": "timestamp:8",  # at most one capture per day
    }
    r = get(CDX, params=params)
    time.sleep(PAUSE)
    if r.status_code != 200 or not r.text.strip():
        return []
    rows = json.loads(r.text)
    return [tuple(row) for row in rows[1:]]  # drop header row


def closest_to_jan1(captures, year):
    jan1 = datetime(year, 1, 1)
    best, best_d = None, None
    for ts, original, digest in captures:
        d = abs(datetime.strptime(ts[:14], "%Y%m%d%H%M%S") - jan1)
        if best is None or d < best_d:
            best, best_d = (ts, original, digest), d
    return best


def fetch_snapshot(ts, original):
    wb = f"https://web.archive.org/web/{ts}id_/{original}"
    r = get(wb)
    time.sleep(PAUSE)
    if r.status_code != 200:
        raise RuntimeError(f"snapshot fetch returned {r.status_code}")
    return wb, r.content


def in_domain_pages():
    with open(SRC_MANIFEST, encoding="utf-8") as f:
        m = json.load(f)
    pages = []
    for s in m["sources"]:
        host = urlparse(s["url"]).netloc.lower()
        if host in IN_DOMAIN_HOSTS:
            pages.append(s["url"])
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", nargs="+", type=int, default=list(range(2019, 2026)))
    ap.add_argument("--only", nargs="*", default=[], help="only pages whose URL contains one of these")
    ap.add_argument("--refresh", action="store_true", help="refetch years already marked ok")
    args = ap.parse_args()

    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    manifest = {"generated_at_utc": None, "snapshots": []}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            manifest = json.load(f)
    entries = {(e["url"], e["year"]): e for e in manifest["snapshots"]}

    pages = in_domain_pages()
    if args.only:
        pages = [p for p in pages if any(s in p for s in args.only)]

    def save():
        manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifest["snapshots"] = [entries[k] for k in sorted(entries)]
        with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")

    for url in pages:
        slug = slug_for(url)
        cdx_url = url.split("#")[0]  # fragments are not part of the archived URL
        print(f"\n{url}")
        for year in args.years:
            key = (url, year)
            if key in entries and entries[key]["status"] == "ok" and not args.refresh:
                print(f"  {year}: already saved ({entries[key]['snapshot_timestamp']})")
                continue
            entry = {"url": url, "slug": slug, "year": year, "cdx_url": cdx_url,
                     "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "status": None, "snapshot_timestamp": None, "wayback_url": None,
                     "files": {}, "sha256_html": None, "sha256_text": None, "text_chars": 0,
                     "captures_in_year": 0, "note": ""}
            try:
                caps = captures_in_year(cdx_url, year)
                entry["captures_in_year"] = len(caps)
                if not caps:
                    entry["status"] = "no_snapshot"
                    print(f"  {year}: no 200 capture in that year")
                else:
                    ts, original, digest = closest_to_jan1(caps, year)
                    wb, html = fetch_snapshot(ts, original)
                    text = html_to_text(html.decode("utf-8", errors="replace"))
                    base = f"{slug}_{year}_{ts}"
                    hp = os.path.join(ARCHIVE_DIR, base + ".html")
                    tp = os.path.join(ARCHIVE_DIR, base + ".txt")
                    with open(hp, "wb") as f:
                        f.write(html)
                    with open(tp, "w", encoding="utf-8", newline="\n") as f:
                        f.write(text)
                    entry.update(status="ok", snapshot_timestamp=ts, wayback_url=wb,
                                 files={"html": os.path.relpath(hp, ROOT).replace("\\", "/"),
                                        "text": os.path.relpath(tp, ROOT).replace("\\", "/")},
                                 sha256_html=sha256(html), sha256_text=sha256(text.encode("utf-8")),
                                 text_chars=len(text))
                    print(f"  {year}: {ts}  ({len(caps)} captures that year, {len(text)} chars text)")
            except Exception as e:
                entry["status"] = "failed"
                entry["note"] = f"{e.__class__.__name__}: {e}"[:300]
                print(f"  {year}: FAILED {entry['note']}")
            entries[key] = entry
            save()

    save()
    print("\n=== Snapshot years obtained per page ===")
    for url in pages:
        got = [str(y) for y in args.years if entries.get((url, y), {}).get("status") == "ok"]
        missing = [str(y) for y in args.years if entries.get((url, y), {}).get("status") != "ok"]
        print(f"  {url}\n     got: {', '.join(got) or '-'}   missing: {', '.join(missing) or '-'}")
    print(f"\nwrote {os.path.relpath(MANIFEST, ROOT)}")


if __name__ == "__main__":
    main()
