'''
This tool allows the agent to search the web, restricted to an allowlist of domains.
It is off by default: the main experiments run without web access, and web access is tested
as a separate configuration ("agent + web").

Reasons for being off by default and restricted:
- Prevent leakage of the answer (pages can state HS codes directly; codes in results are masked)
- Reproducibility (results are cached, a re-run reads the cache instead of the live web)
- Data protection (only generic queries leave the company, no internal identifiers)
'''
####IMPORTS########
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
# same masking rules as for the SAP texts
import sys
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from harness.masking import mask            
###################

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"

root_dir = Path(__file__).resolve().parent.parent
CACHE = root_dir / "data/cache/web"
CACHE.mkdir(parents=True, exist_ok=True)

# Here I define which websites the agent may use. Subdomains are included automatically
# (e.g. "europa.eu" also allows "ec.europa.eu"). Changing this list changes the experiment,
# so it is part of the run configuration and goes into the cache key.
ALLOWED_DOMAINS = [
    # Prior rulings on comparable goods
    "ec.europa.eu", # EU EBTI (Binding Tariff Information), TARIC
    "cbp.gov", # US CROSS customs rulings (rulings.cbp.gov)

    # Scope of headings and subheadings
    "eur-lex.europa.eu", # EU Combined Nomenclature Explanatory Notes, classification regulations
    "admin.ch", # CH BAZG explanatory notes, Tares (swiss customs tariff)

    # International interpretation
    "wcoomd.org", # World Customs Organization: classification opinions, HS 2022 legal notes

    # Product understanding
    "weidmann-group.com", # Weidmann product information (materials, trade names, uses)
    "en.wikipedia.org", # Useful for unknown materials and trade names (nomex or crepe paper), but not an authoritative source

]

# Queries that look like internal identifiers are blocked (material IDs, long digit strings)
RE_INTERNAL = re.compile(r"\b[A-Z]\d[A-Z0-9]{2,}\.[A-Z0-9.]+\b|\b\d{6,}\b")


def _allowed(url: str) -> bool:
    """
    This function checks whether a URL belongs to an allowed domain (or a subdomain of one).
    """
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def web_search(query: str, k: int = 5) -> str:
    """
    This function searches the allowed websites for product understanding: materials, trade names,
    uses, and how comparable products are classified. Codes in the results are masked.
    """
    if RE_INTERNAL.search(query):
        return json.dumps({"error": "query contains internal identifiers; rephrase generically"})

    # The cache key includes the allowlist, so changing the websites never returns old results
    key_src = json.dumps({"q": query, "k": k, "domains": ALLOWED_DOMAINS}, sort_keys=True)
    cached = CACHE / f"{hashlib.sha256(key_src.encode()).hexdigest()[:16]}.json"
    if cached.exists():
        return cached.read_text(encoding="utf-8")

    # Restrict the search to the allowed sites with Brave's site: operator
    sites = " OR ".join(f"site:{d}" for d in ALLOWED_DOMAINS)
    r = requests.get(
        BRAVE_URL,
        headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"], "Accept": "application/json"},
        params={"q": f"{query} ({sites})", "count": 20, "search_lang": "en", "safesearch": "strict"},
        timeout=15)
    r.raise_for_status()

    # Hard filter: only results from allowed domains reach the agent, codes masked
    raw = r.json().get("web", {}).get("results", [])
    results = [{"title": mask(x.get("title", "")),
                "url": x.get("url"),
                "snippet": mask(x.get("description", ""))[:300]}
               for x in raw if _allowed(x.get("url", ""))][:k]

    out = json.dumps({"query": query,
                      "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "allowed_domains": ALLOWED_DOMAINS,
                      "n_filtered_out": len(raw) - len([x for x in raw if _allowed(x.get("url", ""))]),
                      "results": results}, ensure_ascii=False)
    cached.write_text(out, encoding="utf-8")
    return out