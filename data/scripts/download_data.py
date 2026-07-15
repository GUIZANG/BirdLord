"""Download bird knowledge data from public APIs for the BirdLord RAG data layer.

Sources (all real, public APIs):
  - Wikidata SPARQL / API : species list, common name, scientific name, image, short description
  - GBIF API              : full taxonomic backbone (kingdom..species)
  - DBpedia               : Wikipedia abstract text (used because en.wikipedia.org is
                            unreachable from this network; DBpedia mirrors Wikipedia content)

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
from pathlib import Path
from urllib.parse import quote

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

USER_AGENT = "BirdLord/0.1 (RAG dataset builder; contact: local research use)"
WDQS_URL = "https://query.wikidata.org/sparql"
GBIF_MATCH_URL = "https://api.gbif.org/v1/species/match"
DBPEDIA_URL = "https://dbpedia.org/data/{}.json"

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
SELECT ?item ?itemLabel ?sciname ?image ?desc WHERE {{
  ?item wdt:P31 wd:Q16521 ;          # instance of: taxon
        wdt:P105 wd:Q7432 ;          # taxon rank: species
        wdt:P171* wd:Q5113 ;         # parent taxon (transitive): Aves (birds)
        wdt:P225 ?sciname ;          # taxon name (scientific)
        wdt:P18 ?image .             # image (require -> higher quality entries)
  ?item schema:description ?desc FILTER (lang(?desc) = "en") .
  ?item rdfs:label ?itemLabel FILTER (lang(?itemLabel) = "en") .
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

    record = {
        "scientificName": data.get("scientificName", ""),
        "kingdom": data.get("kingdom", ""),
        "phylum": data.get("phylum", ""),
        "class": data.get("class", ""),
        "order": data.get("order", ""),
        "family": data.get("family", ""),
        "genus": data.get("genus", ""),
        "species": data.get("species", ""),
        "matchType": data.get("matchType", ""),
        "confidence": data.get("confidence", 0),
    }
    out_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


# --------------------------------------------------------------------------- #
# 3. DBpedia: Wikipedia abstract text
# --------------------------------------------------------------------------- #
def download_wikipedia_abstract(name: str) -> dict | None:
    """Fetch the Wikipedia abstract for `name` via DBpedia. Cached per page."""
    out_file = WIKIPEDIA_DIR / f"{safe_filename(name)}.json"
    if out_file.exists():
        try:
            return json.loads(out_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    page = name.replace(" ", "_")
    resp = http_get(DBPEDIA_URL.format(quote(page)))
    if resp is None:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None

    resource = f"http://dbpedia.org/resource/{page}"
    node = data.get(resource, {})
    abstract = ""
    for entry in node.get("http://dbpedia.org/ontology/abstract", []):
        if entry.get("lang") == "en":
            abstract = entry.get("value", "")
            break

    if not abstract:                      # no English abstract -> skip caching empties
        return None

    record = {
        "title": name,
        "url": f"https://en.wikipedia.org/wiki/{page}",
        "text": abstract,
        "source": "DBpedia (Wikipedia abstract)",
    }
    out_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def main() -> None:
    log.info("=== BirdLord data download start (target=%d, pool=%d) ===",
             TARGET_SPECIES, POOL_SIZE)

    species = download_wikidata()
    if not species:
        log.error("No species from Wikidata; nothing to do.")
        return

    kept = 0
    for i, sp in enumerate(species, 1):
        if kept >= TARGET_SPECIES:
            log.info("Reached target of %d species, stopping.", TARGET_SPECIES)
            break

        sci = sp["scientific_name"]
        name = sp["name"] or sci
        log.info("[%d/%d] %s (%s)", i, len(species), name, sci)

        gbif = download_gbif(sci)
        time.sleep(SLEEP_BETWEEN)

        # Prefer the common English name for the Wikipedia lookup, fall back to sci name.
        wiki = download_wikipedia_abstract(name)
        if wiki is None and name != sci:
            wiki = download_wikipedia_abstract(sci)
        time.sleep(SLEEP_BETWEEN)

        if wiki is not None:              # only count species with real descriptive text
            kept += 1

    # count what we actually have on disk
    n_wiki = len(list(WIKIPEDIA_DIR.glob("*.json")))
    n_gbif = len(list(GBIF_DIR.glob("*.json")))
    log.info("=== Download complete: wikidata=%d  gbif=%d  wikipedia=%d ===",
             len(species), n_gbif, n_wiki)


if __name__ == "__main__":
    main()
