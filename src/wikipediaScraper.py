import re
import json
import time
from typing import Dict, List, Tuple, Optional

import requests
from bs4 import BeautifulSoup

USER_AGENT = "sp500-reddit-nlp/multi-year/1.0 (sample@example.com)"
WIKI_API = "https://en.wikipedia.org/w/api.php"

SNAPSHOTS = [
    {
        "label": "2012-01-01",
        "cutoff_iso": "2012-01-01T23:59:59Z",
        "sp500_url": "https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid=468828011",
    },
    {
        "label": "2013-01-01",
        "cutoff_iso": "2013-01-01T23:59:59Z",
        "sp500_url": "https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid=530268767",
    },
    {
        "label": "2014-01-01",
        "cutoff_iso": "2014-01-01T23:59:59Z",
        "sp500_url": "https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid=588150360",
    },
    {
        "label": "2015-01-01",
        "cutoff_iso": "2015-01-01T23:59:59Z",
        "sp500_url": "https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid=640147366",
    },
    {
        "label": "2016-01-01",
        "cutoff_iso": "2016-01-01T23:59:59Z",
        "sp500_url": "https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid=697200065",
    },
]

REQUEST_DELAY = 0.2

def http_get(url: str, params: dict = None) -> requests.Response:
    headers = {"User-Agent": USER_AGENT}
    r = requests.get(url, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    return r

def read_company_list(path: str) -> Dict[str, str]:
    """
    company_list.txt: "Ticker,Company Name"
    returns: {TICKER -> COMPANY NAME}
    """
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.lstrip("\ufeff").strip()
            if not line:
                continue
            if i == 0 and "ticker" in line.lower():
                # header
                continue
            if line.lower().startswith("continued"):
                continue
            parts = line.split(",", 1)
            if len(parts) != 2:
                continue
            ticker = parts[0].strip().upper()
            name = parts[1].strip()
            out[ticker] = name
    return out


def normalize_name(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def load_sp500_for_snapshot(sp500_url: str) -> Dict[str, str]:
    """
    Fetch a specific oldid for "List of S&P 500 companies" and return:
    display_name_in_table -> wiki_title
    """
    resp = http_get(sp500_url)
    soup = BeautifulSoup(resp.text, "html.parser")
    name_to_title = {}
    for table in soup.find_all("table", {"class": "wikitable"}):
        for row in table.find_all("tr")[1:]:
            cols = row.find_all(["td", "th"])
            if len(cols) < 2:
                continue
            company_cell = cols[1]
            link = company_cell.find("a")
            if not link:
                continue
            display_name = company_cell.get_text(strip=True)
            href = link.get("href", "")
            if href.startswith("/wiki/"):
                name_to_title[normalize_name(display_name)] = href[len("/wiki/"):]
    return name_to_title


def fetch_revision_wikitext(title: str, cutoff_iso: str) -> Tuple[str, str]:
    """
    return (wikitext, timestamp)
    """
    params = {
        "action": "query",
        "format": "json",
        "prop": "revisions",
        "titles": title,
        "rvlimit": 1,
        "rvprop": "ids|timestamp|content",
        "rvslots": "main",
        "rvstart": cutoff_iso,
        "rvdir": "older",
        "redirects": 1,
    }
    r = http_get(WIKI_API, params=params)
    data = r.json()
    pages = data["query"]["pages"]
    page = next(iter(pages.values()))
    if "revisions" not in page:
        raise ValueError(f"No revision for {title} on/before {cutoff_iso}")
    rev = page["revisions"][0]
    return rev["slots"]["main"]["*"], rev["timestamp"]


def extract_infobox_raw(wikitext: str) -> Optional[str]:
    m = re.search(r"\{\{[Ii]nfobox", wikitext)
    if not m:
        return None
    start = m.start()
    text = wikitext[start:]
    depth = 0
    i = 0
    while i < len(text):
        if text.startswith("{{", i):
            depth += 1
            i += 2
            continue
        if text.startswith("}}", i):
            depth -= 1
            i += 2
            if depth == 0:
                return text[:i]
            continue
        i += 1
    return text


def remove_templates(text: str) -> str:
    for _ in range(5):
        new_text = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if new_text == text:
            break
        text = new_text
    return text


def clean_wikilinks(s: str) -> str:
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"<.*?>", "", s)
    s = remove_templates(s)
    return s.strip()


def split_brish(val: str) -> List[str]:
    parts = re.split(r"<br\s*/?>|\n|•|\*", val, flags=re.IGNORECASE)
    out = []
    for p in parts:
        p = clean_wikilinks(p)
        if p:
            out.append(p)
    seen, final = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            final.append(x)
    return final


def extract_field_lines(infobox: str) -> dict:
    fields = {}
    for line in infobox.splitlines():
        if line.lstrip().startswith("|"):
            body = line.lstrip()[1:]
            if "=" in body:
                key, val = body.split("=", 1)
                key = (
                    key.strip()
                    .lower()
                    .replace(" ", "")
                    .replace("_", "")
                )
                fields[key] = val.strip()
    return fields


def extract_products_from_infobox_block(infobox: str) -> List[str]:
    lines = infobox.splitlines()
    start_idx = None
    for i, line in enumerate(lines):
        if re.match(r"\|\s*products\s*=", line, flags=re.IGNORECASE):
            start_idx = i
            break
    if start_idx is None:
        return []
    collected = []
    for j in range(start_idx + 1, len(lines)):
        nxt = lines[j]
        if nxt.startswith("|"):
            break
        collected.append(nxt)

    products = []
    for line in collected:
        line = line.strip()
        low = line.lower()
        if "border:none" in low or "padding:0" in low or "products list" in low:
            continue
        if line.startswith("|") and "=" in line:
            _, rhs = line.split("=", 1)
            rhs = re.sub(r"^<li>\s*", "", rhs.strip(), flags=re.IGNORECASE)
            rhs = clean_wikilinks(rhs)
            if rhs:
                products.append(rhs)
        elif line.lower().startswith("<li>"):
            rhs = re.sub(r"^<li>\s*", "", line, flags=re.IGNORECASE)
            rhs = clean_wikilinks(rhs)
            if rhs:
                products.append(rhs)

    seen, out = set(), []
    for p in products:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def extract_products_from_sections(wikitext: str) -> List[str]:
    """
    Fallback: scan for headings containing 'product'
    and collect bullet lines.
    """
    lines = wikitext.splitlines()
    in_products = False
    products = []
    for line in lines:
        m = re.match(r"^(=+)\s*(.+?)\s*\1\s*$", line)
        if m:
            title = m.group(2).strip().lower()
            if "product" in title:
                in_products = True
            else:
                in_products = False
            continue

        if in_products and line.lstrip().startswith("*"):
            item = line.lstrip().lstrip("*").strip()
            item = clean_wikilinks(item)
            if item and not item.lower().startswith("see also"):
                products.append(item)

    seen, out = set(), []
    for p in products:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


_redirect_cache: Dict[str, List[str]] = {}


def get_redirect_aliases(title: str) -> List[str]:
    if title in _redirect_cache:
        return _redirect_cache[title]
    aliases = []
    blcontinue = None
    while True:
        params = {
            "action": "query",
            "list": "backlinks",
            "bltitle": title,
            "blfilterredir": "redirects",
            "bllimit": "500",
            "format": "json",
        }
        if blcontinue:
            params["blcontinue"] = blcontinue
        r = http_get(WIKI_API, params=params)
        data = r.json()
        aliases.extend([b["title"] for b in data.get("query", {}).get("backlinks", []) if "title" in b])
        blcontinue = data.get("continue", {}).get("blcontinue")
        if not blcontinue:
            break
    _redirect_cache[title] = aliases
    return aliases


def filter_alias(alias: str) -> bool:
    lower = alias.lower()
    bad_prefixes = (
        "talk:", "wikipedia:", "user:", "file:", "draft:", "portal:",
        "template:", "category:", "help:", "module:", "mediawiki:",
    )
    if any(lower.startswith(bp) for bp in bad_prefixes):
        return False
    if ".com" in lower or ".org" in lower or ".net" in lower:
        return False
    if len(alias) > 80:
        return False
    return True


def name_variants(company_name: str, page_title: str, ticker: str) -> List[str]:
    variants = set()
    for s in (company_name, page_title.replace("_", " ")):
        if not s:
            continue
        s = s.strip()
        variants.add(s)
        # strip suffixes
        variants.add(re.sub(r",?\s+(Inc\.?|Corporation|Corp\.?|Co\.?|Company)$", "", s, flags=re.I))
        # strip parentheses
        variants.add(re.sub(r"\s*\(.*?\)\s*$", "", s))
        # & -> and
        variants.add(s.replace("&", "and"))
    variants.add(ticker.upper())
    return [v for v in variants if v and len(v) > 1]


def merge_list_field(dst: List[str], src: List[str]):
    for item in src:
        if item not in dst:
            dst.append(item)


def main(company_list_path: str, output_path: str):
    ticker_to_name = read_company_list(company_list_path)
    print(f"[INFO] loaded {len(ticker_to_name)} companies from {company_list_path}")

    result: Dict[str, dict] = {}

    for snap in SNAPSHOTS:
        label = snap["label"]
        cutoff_iso = snap["cutoff_iso"]
        sp500_url = snap["sp500_url"]

        print(f"\n=== Processing snapshot {label} ===")
        sp500_map = load_sp500_for_snapshot(sp500_url)
        print(f"[{label}] S&P list size: {len(sp500_map)}")

        for raw_ticker, company_name in ticker_to_name.items():
            ticker = raw_ticker.upper()

            norm_name = normalize_name(company_name)
            title = None
            if norm_name in sp500_map:
                title = sp500_map[norm_name]
            else:
                for sp_name, sp_title in sp500_map.items():
                    if sp_name.lower() == norm_name.lower():
                        title = sp_title
                        break

            if not title:
                continue

            print(f"[{label}] {ticker} -> {title}")

            try:
                wikitext, ts = fetch_revision_wikitext(title, cutoff_iso)
            except Exception as e:
                print(f"[{label}] {ticker} ERROR fetching page: {e}")
                time.sleep(REQUEST_DELAY)
                continue

            infobox = extract_infobox_raw(wikitext)
            if not infobox:
                time.sleep(REQUEST_DELAY)
                continue

            fields = extract_field_lines(infobox)

            # get or create entry
            if ticker not in result:
                result[ticker] = {
                    "ticker": ticker,
                    "name": company_name,  # from file
                    "aliases": [],
                    "industry": None,
                    "founders": [],
                    "key_people": [],
                    "subsidiaries": [],
                    "products": [],
                    "last_updated": [],
                }
            entry = result[ticker]

            industry_raw = fields.get("industry")
            if entry["industry"] is None and industry_raw:
                entry["industry"] = ", ".join(split_brish(industry_raw))

            founders_raw = fields.get("founder") or fields.get("founders")
            if founders_raw:
                merge_list_field(entry["founders"], split_brish(founders_raw))

            # key people
            keypeople_raw = fields.get("keypeople")
            if keypeople_raw:
                merge_list_field(entry["key_people"], split_brish(keypeople_raw))

            # subsidiaries
            subs_raw = (
                fields.get("subsid")
                or fields.get("subsidiaries")
                or fields.get("subsidiary")
            )
            if subs_raw:
                merge_list_field(entry["subsidiaries"], split_brish(subs_raw))

            # products
            products = extract_products_from_infobox_block(infobox)
            if not products:
                products = extract_products_from_sections(wikitext)
            if products:
                merge_list_field(entry["products"], products)

            redirect_aliases = get_redirect_aliases(title)
            filtered_aliases = [a for a in redirect_aliases if filter_alias(a)]
            variants = name_variants(company_name, title, ticker)
            merge_list_field(entry["aliases"], variants)
            merge_list_field(entry["aliases"], filtered_aliases)

            if ts not in entry["last_updated"]:
                entry["last_updated"].append(ts)

            time.sleep(REQUEST_DELAY)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] wrote {len(result)} companies to {output_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python sp500_multiyear_extractor.py company_list.txt output.json")
        raise SystemExit(1)
    main(sys.argv[1], sys.argv[2])
