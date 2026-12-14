"""Scrape SATP's Maoist-insurgency entries with their districts (GitHub #5).

Three stages, each cached as raw HTML so a rerun fetches only what is missing:
  1. national month pages (india-maoistinsurgency-Mon-YYYY): every entry's date and text
  2. each district's main page (from the district index): the years it has entries
  3. district month pages for those years: which districts list each entry
An entry's districts are the district pages that show the same entry (SATP shows the same
text on the national, state and district pages): same date and text, ignoring case, spacing
and punctuation; failing that, the same text elsewhere in the month, or the same date and
first 100 characters. Entries on no district page get districts from "X District" in their
text, matched to SATP's district names (district_source: satp_page, text or none). Entry IDs
on the pages (ll1, ll2, ...) are only positions, so each entry gets a stable ID from its date
and text. District links in SATP's index may hold spaces, capitals and other characters
("jharkhand-west singhbhum", "telangana-bhadradri "): they are URL-encoded, and a link that
shows no years is retried without its trailing space, then with the district's full name.

SATP's terms: its material is for academic and research purposes, and may not be
reproduced or copied without the owners' consent. The HTML and the entries stay local
(default ~/Documents/satp-scrape, outside the repository); do not publish the text.

Usage (from the repository root; about 5 s between requests):
    python scraping/scrape_satp.py --start 2017-01 --end 2026-12            # all stages
    python scraping/scrape_satp.py --start 2017-01 --end 2026-12 --stage 1  # national only
    python scraping/scrape_satp.py --refresh 2026-12   # refetch an incomplete month
Output: <out>/entries.csv (entry_id, date, month, position, state, districts, district_source,
text, url)
"""

import argparse
import difflib
import hashlib
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from bs4 import BeautifulSoup

SITE = "https://www.satp.org"
BASE = f"{SITE}/terrorist-activity/india-maoistinsurgency"
INDEX = f"{SITE}/terroristactivity/district/india"
HEADERS = {"User-Agent": "Mozilla/5.0 (academic research; contact via the site's form)"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2017-01")
ap.add_argument("--end", default="2026-12")
ap.add_argument("--stage", type=int, choices=[1, 2, 3], help="stop after this stage")
ap.add_argument("--refresh", nargs="*", default=[], help="months (YYYY-MM) to refetch everywhere")
ap.add_argument("--delay", type=float, default=5.0)
ap.add_argument("--only", help="regex on district slugs (state-district), for testing")
ap.add_argument("--out", type=Path, default=Path("~/Documents/satp-scrape"))
args = ap.parse_args()
OUT = args.out.expanduser()
last_request = 0.0


def month_list(start, end):
    y, m = map(int, start.split("-"))
    y2, m2 = map(int, end.split("-"))
    out = []
    while (y, m) <= (y2, m2):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def suffix(month):
    y, m = month.split("-")
    return f"{MONTHS[int(m) - 1]}-{y}"


def slug_of(link):
    """Folder name for a district link: lowercase, anything else as hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", link.lower()).strip("-")


def norm(text):
    """Text for matching: lowercase letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def fetch(url, path, refresh=False, guess=False):
    """Return the page's HTML, from the cache when there; None if SATP has no such page.
    guess: the link is one of our guesses at a district's address, so any error means no page."""
    global last_request
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    for attempt in range(4):
        wait = args.delay - (time.time() - last_request)
        if wait > 0:
            time.sleep(wait)
        last_request = time.time()
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
        except requests.RequestException as e:
            print(f"  {url}: {e}; retrying", flush=True)
            time.sleep(30 * (attempt + 1))
            continue
        if r.status_code == 200:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(r.text, encoding="utf-8")
            return r.text
        if r.status_code in (400, 404) or guess:  # 400: a link SATP cannot read ("&" in a name)
            return None
        print(f"  {url}: HTTP {r.status_code}; retrying", flush=True)
        time.sleep(60 * (attempt + 1))
    sys.exit(f"giving up on {url}")


def entries(html, month):
    """(position, date, text) for each entry on a month page."""
    rows = []
    for pos, div in enumerate(BeautifulSoup(html, "html.parser").find_all("div", class_="more"), 1):
        cell = div.find_parent("tr").find("td", style="width: 15%;")
        day = re.search(r"(\d+)\s*$", cell.get_text(" ", strip=True).replace("\xa0", " ")) if cell else None
        text = div.get_text(" ", strip=True).removesuffix("Read less...").strip()
        rows.append((pos, f"{month}-{int(day.group(1)):02d}" if day else None, re.sub(r"\s+", " ", text)))
    return rows


months = month_list(args.start, args.end)
refresh = set(args.refresh)

# --- 1. national month pages ---
print(f"stage 1: {len(months)} national month pages", flush=True)
national = {}
for month in months:
    html = fetch(f"{BASE}-{suffix(month)}", OUT / "pages" / "national" / f"{month}.html", month in refresh)
    national[month] = entries(html, month) if html else []
print(f"  {sum(map(len, national.values()))} entries", flush=True)
if args.stage == 1:
    sys.exit()

# --- 2. district index and each district's main page ---
index = BeautifulSoup(fetch(INDEX, OUT / "pages" / "district-index.html"), "html.parser")
districts = {}  # slug -> [state slug, district name, link as SATP writes it]
for a in index.find_all("a", href=True):
    m = re.search(r"terrorist-activity/india-maoistinsurgency-([a-z]+)-(.+)$", a["href"])
    if m:
        link = f"{m.group(1)}-{m.group(2)}"
        districts.setdefault(slug_of(link), [m.group(1), a.get_text(strip=True), link])
if args.only:
    districts = {s: v for s, v in districts.items() if re.search(args.only, s)}
print(f"stage 2: {len(districts)} district main pages", flush=True)
years_wanted = {m[:4] for m in months}
active = {}  # slug -> years with entries, within the range
for i, slug in enumerate(sorted(districts), 1):
    state, name, link = districts[slug]
    # the link as written; without a trailing space; with the district's full name
    tries = list(dict.fromkeys([link, link.strip(), f"{state}-{name.lower()}"]))
    for t in tries:
        html = fetch(f"{BASE}-{quote(t)}", OUT / "pages" / "district-main" / f"{quote(t, safe='')}.html",
                     guess=t != link) or ""
        # the "Timeline- YYYY" links list the years with entries; the month links on every page
        # cover the current year whether or not the district has entries, so they are not used
        years = set(re.findall(r"Timeline- (\d{4})", html))
        if years:
            districts[slug][2] = t
            break
    if years & years_wanted:
        active[slug] = sorted(years & years_wanted)
    if i % 50 == 0:
        print(f"  {i}/{len(districts)}; {len(active)} with entries in range", flush=True)
todo3 = [(s, m) for s in active for m in months if m[:4] in active[s]]
print(f"  {len(active)} districts with entries in range; stage 3 has {len(todo3)} pages "
      f"(about {len(todo3) * args.delay / 3600:.1f} hours uncached)", flush=True)
if args.stage == 2:
    sys.exit()

# --- 3. district month pages ---
print("stage 3: district month pages", flush=True)
where, where_month, where_start = {}, {}, {}  # matching keys -> district slugs
for i, (slug, month) in enumerate(todo3, 1):
    html = fetch(f"{BASE}-{quote(districts[slug][2])}-{suffix(month)}",
                 OUT / "pages" / "district" / slug / f"{month}.html", month in refresh)
    for _, date, text in entries(html, month) if html else []:
        n = norm(text)
        where.setdefault((date, n), set()).add(slug)
        where_month.setdefault((month, n), set()).add(slug)
        where_start.setdefault((date, n[:100]), set()).add(slug)
    if i % 200 == 0:
        print(f"  {i}/{len(todo3)}", flush=True)

# --- districts named in the text, for entries on no district page ---
aliases = {}  # normalized name -> slugs; "Kabirdham/ Kawardha", "Kaimur (Bhabua)" give two names each
for slug, (state, name, _) in districts.items():
    for alias in re.split(r"[/(),]", name):
        alias = re.sub(r"\bdistrict\b", "", alias, flags=re.I).strip()
        if len(alias) > 2:
            aliases.setdefault(norm(alias), set()).add(slug)
NAMED = re.compile(r"((?:[A-Z][\w'-]+(?: [A-Z][\w'-]+){0,2})(?:(?:, | and | & )[A-Z][\w'-]+(?: [A-Z][\w'-]+){0,2})*)"
                   r" [Dd]istricts?\b")


def named_districts(text):
    """Slugs of the districts a text names as "X District" or "X and Y Districts"."""
    found = set()
    for group in NAMED.findall(text):
        for part in re.split(r", | and | & ", group):
            words = re.sub(r"'s\b", "", part).split()
            for k in range(len(words)):  # "Chhattisgarh Sukma" -> "Sukma"
                n = norm(" ".join(words[k:]))
                close = aliases.get(n) or [s for a in difflib.get_close_matches(n, aliases, n=1, cutoff=0.85)
                                           for s in aliases[a]]
                if close:
                    found |= set(close)
                    break
    by_name = {}
    for s in found:  # a name in two states (Aurangabad, Bilaspur): keep the state the text names
        by_name.setdefault(districts[s][1], []).append(s)
    keep = set()
    for slugs in by_name.values():
        named = [s for s in slugs if norm(districts[s][0]) in norm(text)]
        keep |= set(slugs if len(slugs) == 1 else named)
    return keep


rows = []
for month, items in national.items():
    for pos, date, text in items:
        n = norm(text)
        slugs = where.get((date, n)) or where_month.get((month, n)) or where_start.get((date, n[:100]))
        source = "satp_page" if slugs else "none"
        if not slugs:
            slugs = named_districts(text)
            source = "text" if slugs else "none"
        slugs = sorted(slugs or [])
        rows.append({
            "entry_id": hashlib.sha1(f"{date}|{text}".encode()).hexdigest()[:12],
            "date": date, "month": month, "position": pos,
            "state": ";".join(sorted({districts[s][0] for s in slugs})),
            "districts": ";".join(f"{districts[s][0]}/{districts[s][1]}" for s in slugs),
            "district_source": source,
            "text": text, "url": f"{BASE}-{suffix(month)}",
        })
out = pd.DataFrame(rows)
dupes = out.entry_id.duplicated().sum()  # SATP lists a few entries twice in a month
out = out.drop_duplicates("entry_id")
out.to_csv(OUT / "entries.csv", index=False)
n = len(out)
print(f"{n} entries ({dupes} listed twice, kept once); {(out.districts != '').mean():.1%} with a district, "
      f"{out.districts.str.contains(';').mean():.1%} with more than one; district from: "
      + ", ".join(f"{k} {v:.1%}" for k, v in out.district_source.value_counts(normalize=True).items()), flush=True)
