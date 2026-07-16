"""Download bird knowledge data from public APIs for the BirdLord RAG data layer.

Sources (all real, public APIs):
  - Wikidata SPARQL : species list, common name, scientific name, image, English
                      short description, and the exact enwiki page title
  - GBIF API        : full taxonomic backbone (kingdom..species) + English
                      descriptive sections (distribution/habitat/... when available)

Note: en.wikipedia.org / api.wikimedia.org / DBpedia abstracts are unreachable or
empty on this network, so full Wikipedia article text is not fetched here. The
`description` comes from Wikidata; descriptive sections come from GBIF. Nothing is
fabricated -- fields with no real source are left empty.

Design goals:
  - requests only, robust exception handling
  - resumable: never re-download a file that already exists
  - logging to stdout + data/scripts/download.log
  - polite: User-Agent + small delays, retries with backoff

Run:
    python download_data.py            # from data/scripts/
    python data/scripts/download_data.py

Config via env vars:
    BIRDLORD_TARGET   number of clean species to aim for   (default 200)
    BIRDLORD_POOL     Wikidata candidate pool size          (default 600)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent          # -> data/
RAW_DIR = BASE_DIR / "raw"
WIKIDATA_DIR = RAW_DIR / "wikidata"
WIKIPEDIA_DIR = RAW_DIR / "wikipedia"
GBIF_DIR = RAW_DIR / "gbif"

for d in (WIKIDATA_DIR, WIKIPEDIA_DIR, GBIF_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
TARGET_SPECIES = int(os.getenv("BIRDLORD_TARGET", "200"))
POOL_SIZE = int(os.getenv("BIRDLORD_POOL", "600"))
# how many candidate species to actually enrich (GBIF + Wikipedia). We process a
# bit more than TARGET because some candidates have no English Wikipedia abstract.
PROCESS_LIMIT = int(os.getenv("BIRDLORD_PROCESS", str(int(TARGET_SPECIES * 1.6))))
MAX_WORKERS = int(os.getenv("BIRDLORD_WORKERS", "6"))

USER_AGENT = "BirdLord/0.1 (RAG dataset builder; contact: local research use)"
WDQS_URL = "https://query.wikidata.org/sparql"
GBIF_MATCH_URL = "https://api.gbif.org/v1/species/match"
GBIF_DESC_URL = "https://api.gbif.org/v1/species/{key}/descriptions"
# iNaturalist mirrors the English Wikipedia intro paragraph per taxon; used as the
# Wikipedia full-text source because en.wikipedia.org is unreachable here.
INAT_SEARCH_URL = "https://api.inaturalist.org/v1/taxa"
INAT_TAXON_URL = "https://api.inaturalist.org/v1/taxa/{tid}"

# GBIF description "type" -> our schema field. GBIF text is multi-source and
# multilingual; we keep English entries only and never fabricate missing fields.
GBIF_TYPE_MAP = {
    "distribution": "distribution",
    "habitat": "habitat",
    "diet": "diet",
    "food": "diet",
    "behaviour": "behavior",
    "behavior": "behavior",
    "conservation": "conservation",
    "conservationstatus": "conservation",
    "trophicstrategy": "diet",
}

REQUEST_TIMEOUT = 60
SLEEP_BETWEEN = 0.2          # polite delay between per-species calls
MAX_RETRIES = 3

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Path(__file__).with_name("download.log"), encoding="utf-8"),
    ],
)
log = logging.getLogger("download")


# --------------------------------------------------------------------------- #
# HTTP helper with retries
# --------------------------------------------------------------------------- #
def http_get(url: str, *, params=None, headers=None, timeout=REQUEST_TIMEOUT):
    """GET with retries + exponential backoff. Returns Response or None."""
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, headers=hdrs, timeout=timeout)
            if resp.status_code == 200:
                return resp
            log.warning("GET %s -> HTTP %s (attempt %d)", url, resp.status_code, attempt)
        except requests.RequestException as exc:
            log.warning("GET %s failed: %s (attempt %d)", url, exc, attempt)
        time.sleep(1.5 * attempt)
    return None


def safe_filename(name: str) -> str:
    """Make a filesystem-safe slug from a species name."""
    slug = re.sub(r"[^\w.-]+", "_", name.strip())
    return slug.strip("_") or "unnamed"


# --------------------------------------------------------------------------- #
# 1. Wikidata: species list + core fields
# --------------------------------------------------------------------------- #
SPARQL_BIRDS = """
SELECT ?item ?itemLabel ?sciname ?image ?desc ?enwiki WHERE {{
  ?item wdt:P31 wd:Q16521 ;          # instance of: taxon
        wdt:P105 wd:Q7432 ;          # taxon rank: species
        wdt:P171* wd:Q5113 ;         # parent taxon (transitive): Aves (birds)
        wdt:P225 ?sciname ;          # taxon name (scientific)
        wdt:P18 ?image .             # image (require -> higher quality entries)
  ?item schema:description ?desc FILTER (lang(?desc) = "en") .
  ?item rdfs:label ?itemLabel FILTER (lang(?itemLabel) = "en") .
  # exact English Wikipedia page title (sitelink) -> reliable DBpedia lookup key
  ?article schema:about ?item ;
           schema:isPartOf <https://en.wikipedia.org/> ;
           schema:name ?enwiki .
}}
LIMIT {limit}
"""


def download_wikidata() -> list[dict]:
    """Fetch the candidate species pool from Wikidata SPARQL. Cached to disk."""
    out_file = WIKIDATA_DIR / "birds_wikidata.json"
    if out_file.exists():
        log.info("[wikidata] cache hit -> %s", out_file.name)
        return json.loads(out_file.read_text(encoding="utf-8"))

    log.info("[wikidata] querying SPARQL for up to %d candidate species ...", POOL_SIZE)
    resp = http_get(
        WDQS_URL,
        params={"query": SPARQL_BIRDS.format(limit=POOL_SIZE), "format": "json"},
        headers={"Accept": "application/sparql-results+json"},
    )
    if resp is None:
        log.error("[wikidata] query failed, aborting")
        return []

    bindings = resp.json().get("results", {}).get("bindings", [])
    seen: dict[str, dict] = {}
    for b in bindings:
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        if qid in seen:                       # dedupe (multiple images per item)
            continue
        seen[qid] = {
            "id": qid,
            "name": b.get("itemLabel", {}).get("value", ""),
            "scientific_name": b.get("sciname", {}).get("value", ""),
            "taxon": b.get("sciname", {}).get("value", ""),
            "family": "",
            "order": "",
            "image": b.get("image", {}).get("value", ""),
            "description": b.get("desc", {}).get("value", ""),
            "wiki_title": b.get("enwiki", {}).get("value", ""),
        }
    records = list(seen.values())
    out_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("[wikidata] saved %d unique species -> %s", len(records), out_file.name)
    return records


# --------------------------------------------------------------------------- #
# 2. GBIF: full taxonomy per species
# --------------------------------------------------------------------------- #
def download_gbif(scientific_name: str) -> dict | None:
    """Match a scientific name against the GBIF backbone. Cached per species."""
    out_file = GBIF_DIR / f"{safe_filename(scientific_name)}.json"
    if out_file.exists():
        try:
            return json.loads(out_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass  # corrupt cache -> re-download

    resp = http_get(GBIF_MATCH_URL, params={"name": scientific_name, "strict": "false"})
    if resp is None:
        return None
    try:
        data = resp.json()
    except ValueError:
        log.warning("[gbif] bad JSON for %s", scientific_name)
        return None

    usage_key = data.get("usageKey")
    record = {
        "scientificName": data.get("scientificName", ""),
        "kingdom": data.get("kingdom", ""),
        "phylum": data.get("phylum", ""),
        "class": data.get("class", ""),
        "order": data.get("order", ""),
        "family": data.get("family", ""),
        "genus": data.get("genus", ""),
        "species": data.get("species", ""),
        "usageKey": usage_key,
        "matchType": data.get("matchType", ""),
        "confidence": data.get("confidence", 0),
        # English descriptive sections harvested from GBIF (best-effort, may be empty)
        "sections": fetch_gbif_sections(usage_key) if usage_key else {},
    }
    out_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def fetch_gbif_sections(usage_key: int) -> dict:
    """Fetch GBIF descriptions for a taxon and bucket English text by schema field.

    Returns e.g. {"distribution": "...", "habitat": "..."}. Only English entries
    are kept; missing fields are simply absent (never fabricated)."""
    resp = http_get(GBIF_DESC_URL.format(key=usage_key), params={"limit": 100})
    if resp is None:
        return {}
    try:
        results = resp.json().get("results", [])
    except ValueError:
        return {}

    buckets: dict[str, list[str]] = {}
    for r in results:
        field = GBIF_TYPE_MAP.get((r.get("type") or "").lower().replace(" ", ""))
        text = clean_gbif_text(r.get("description") or "")
        if not (field and text):
            continue
        if not is_probably_english(r.get("language"), text):
            continue
        buckets.setdefault(field, [])
        if text not in buckets[field]:
            buckets[field].append(text)
    return {k: " ".join(v) for k, v in buckets.items()}


_TAG_RE = re.compile(r"<[^>]+>")
# GBIF description language tags we explicitly reject (non-English)
_NON_ENGLISH_LANGS = {
    "spa", "es", "fra", "fr", "deu", "de", "por", "pt", "ita", "it", "nld",
    "nl", "rus", "ru", "zho", "zh", "jpn", "ja", "pol", "pl", "swe", "sv",
    "fin", "fi", "dan", "da", "nor", "no", "ces", "cs", "cat", "ca",
}
# common English words used to sniff untagged (language=None) entries
_ENGLISH_HINTS = {
    "the", "and", "are", "is", "in", "of", "to", "a", "with", "from", "found",
    "breeding", "regions", "region", "native", "range", "habitat", "species",
    "widespread", "north", "south", "also", "occurs", "forest", "forests",
}


def is_probably_english(lang, text: str) -> bool:
    """Decide whether a GBIF description entry is English.

    Most GBIF entries carry no language tag, so we accept explicit English,
    reject explicit non-English, and fall back to a stopword sniff for untagged
    text. This keeps English distribution strings while dropping e.g. Spanish."""
    code = (lang or "").lower()
    if code in ("eng", "en"):
        return True
    if code in _NON_ENGLISH_LANGS:
        return False
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if not words:
        return False
    hits = sum(1 for w in words if w in _ENGLISH_HINTS)
    # require at least 2 English hint words, or 1 hit in very short strings
    return hits >= 2 or (hits >= 1 and len(words) <= 4)


def clean_gbif_text(text: str) -> str:
    text = _TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- #
# 3. iNaturalist: full English Wikipedia summary (intro paragraphs)
# --------------------------------------------------------------------------- #
def _inat_search_pick(query: str, sci: str, name: str) -> dict | None:
    """Search iNaturalist and return the taxon matching our species.

    Accepts a result whose scientific name equals `sci`, or whose preferred
    common name equals `name` (case-insensitive). Returns None on no safe match."""
    resp = http_get(INAT_SEARCH_URL, params={"q": query, "rank": "species", "per_page": 5})
    if resp is None:
        return None
    try:
        results = resp.json().get("results", [])
    except ValueError:
        return None

    sci_l = sci.strip().lower()
    name_l = (name or "").strip().lower()
    for t in results:                          # prefer an exact scientific-name match
        if (t.get("name") or "").strip().lower() == sci_l:
            return t
    for t in results:                          # else accept an exact common-name match
        if name_l and (t.get("preferred_common_name") or "").strip().lower() == name_l:
            return t
    return None


def download_wikipedia_summary(scientific_name: str, name: str) -> dict | None:
    """Fetch the English Wikipedia summary for a species via the iNaturalist API.

    iNaturalist stores `wikipedia_summary` (the Wikipedia intro) per taxon, which
    is reachable on this network. Cached under the scientific name."""
    out_file = WIKIPEDIA_DIR / f"{safe_filename(scientific_name)}.json"
    if out_file.exists():
        try:
            return json.loads(out_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    # 1) resolve the iNaturalist taxon: try the scientific name first, then fall
    #    back to the English common name (handles taxonomic synonyms).
    top = _inat_search_pick(scientific_name, scientific_name, name)
    if top is None and name and name != scientific_name:
        top = _inat_search_pick(name, scientific_name, name)
    if top is None:
        return None
    tid = top.get("id")

    # 2) the summary lives on the taxon detail endpoint
    summary = clean_gbif_text(top.get("wikipedia_summary") or "")
    if not summary and tid:
        detail = http_get(INAT_TAXON_URL.format(tid=tid))
        if detail is not None:
            try:
                dres = detail.json().get("results", [])
                if dres:
                    summary = clean_gbif_text(dres[0].get("wikipedia_summary") or "")
            except ValueError:
                pass

    if not summary:
        return None

    page = (name or scientific_name).replace(" ", "_")
    record = {
        "title": name or scientific_name,
        "url": f"https://en.wikipedia.org/wiki/{page}",
        "text": summary,
        "source": "Wikipedia (via iNaturalist)",
    }
    out_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def process_species(sp: dict) -> bool:
    """Enrich one species with GBIF taxonomy + English descriptive sections.

    Returns True if usable taxonomy was obtained. Safe to call repeatedly:
    per-file caching makes it a no-op when already downloaded.
    """
    sci = sp["scientific_name"]
    name = sp.get("name") or sci

    download_gbif(sci)
    wiki = download_wikipedia_summary(sci, name)
    # "usable" here means we obtained a full Wikipedia description paragraph.
    return wiki is not None


def main() -> None:
    log.info("=== BirdLord data download start (target=%d, process=%d, workers=%d) ===",
             TARGET_SPECIES, PROCESS_LIMIT, MAX_WORKERS)

    species = download_wikidata()
    if not species:
        log.error("No species from Wikidata; nothing to do.")
        return

    todo = species[:PROCESS_LIMIT]
    total = len(todo)
    done = 0
    kept = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(process_species, sp): sp for sp in todo}
        for fut in as_completed(futures):
            sp = futures[fut]
            done += 1
            try:
                if fut.result():
                    kept += 1
            except Exception as exc:                       # never let one species kill the run
                log.warning("failed on %s: %s", sp.get("scientific_name"), exc)
            if done % 10 == 0 or done == total:
                log.info("progress %d/%d  (with Wikipedia text: %d)", done, total, kept)

    n_gbif = len(list(GBIF_DIR.glob("*.json")))
    n_wiki = len(list(WIKIPEDIA_DIR.glob("*.json")))
    log.info("=== Download complete: wikidata=%d  gbif=%d  wikipedia=%d ===",
             len(species), n_gbif, n_wiki)


if __name__ == "__main__":
    main()
