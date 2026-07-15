"""Merge raw Wikidata / GBIF / Wikipedia(DBpedia) data into unified bird JSON.

Reads:
    data/raw/wikidata/birds_wikidata.json
    data/raw/gbif/<scientific_name>.json
    data/raw/wikipedia/<name>.json

Writes:
    data/processed/birds.json        (merged, unified schema)
    data/processed/birds_clean.json  (cleaned + deduped + empties dropped)

Run:
    python convert_to_json.py
    python data/scripts/convert_to_json.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from clean_data import clean_text, extract_fields

BASE_DIR = Path(__file__).resolve().parent.parent          # -> data/
RAW_DIR = BASE_DIR / "raw"
WIKIDATA_FILE = RAW_DIR / "wikidata" / "birds_wikidata.json"
GBIF_DIR = RAW_DIR / "gbif"
WIKIPEDIA_DIR = RAW_DIR / "wikipedia"
PROCESSED_DIR = BASE_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
log = logging.getLogger("convert")


def safe_filename(name: str) -> str:
    import re
    slug = re.sub(r"[^\w.-]+", "_", (name or "").strip())
    return slug.strip("_") or "unnamed"


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("could not read %s: %s", path, exc)
        return None


def build_records() -> list[dict]:
    wikidata = load_json(WIKIDATA_FILE) or []
    log.info("loaded %d Wikidata species", len(wikidata))

    records: list[dict] = []
    for sp in wikidata:
        sci = (sp.get("scientific_name") or "").strip()
        name = (sp.get("name") or sci).strip()
        if not sci:
            continue

        sources: list[str] = ["Wikidata"]

        # --- GBIF taxonomy ---
        family = order = ""
        gbif = load_json(GBIF_DIR / f"{safe_filename(sci)}.json")
        if gbif:
            family = gbif.get("family", "") or ""
            order = gbif.get("order", "") or ""
            if family or order:
                sources.append("GBIF")

        # --- Wikipedia abstract (via DBpedia) ---
        description = clean_text(sp.get("description", ""))   # wikidata short desc fallback
        habitat = behavior = diet = distribution = conservation = ""

        wiki = load_json(WIKIPEDIA_DIR / f"{safe_filename(name)}.json")
        if wiki is None and name != sci:
            wiki = load_json(WIKIPEDIA_DIR / f"{safe_filename(sci)}.json")

        if wiki and wiki.get("text"):
            abstract = clean_text(wiki["text"])
            if abstract:
                description = abstract
                fields = extract_fields(abstract)
                habitat = fields["habitat"]
                behavior = fields["behavior"]
                diet = fields["diet"]
                distribution = fields["distribution"]
                conservation = fields["conservation"]
                sources.append("Wikipedia")

        records.append({
            "name": name,
            "scientific_name": sci,
            "taxonomy": {"family": family, "order": order},
            "description": description,
            "habitat": habitat,
            "behavior": behavior,
            "diet": diet,
            "distribution": distribution,
            "conservation": conservation,
            "image": sp.get("image", ""),
            "source": sources,
        })
    return records


def clean_and_dedupe(records: list[dict]) -> list[dict]:
    """Drop empties, dedupe by scientific name, require a real description."""
    seen: set[str] = set()
    cleaned: list[dict] = []
    for r in records:
        sci = r["scientific_name"].lower().strip()
        if not sci or sci in seen:
            continue
        if not r["description"].strip():          # remove empty-text entries
            continue
        seen.add(sci)
        cleaned.append(r)
    return cleaned


def main() -> None:
    records = build_records()
    birds_file = PROCESSED_DIR / "birds.json"
    birds_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("wrote %d merged records -> %s", len(records), birds_file.name)

    cleaned = clean_and_dedupe(records)
    clean_file = PROCESSED_DIR / "birds_clean.json"
    clean_file.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("wrote %d clean records -> %s", len(cleaned), clean_file.name)

    with_wiki = sum(1 for r in cleaned if "Wikipedia" in r["source"])
    with_gbif = sum(1 for r in cleaned if "GBIF" in r["source"])
    log.info("clean set: %d total | %d w/ Wikipedia text | %d w/ GBIF taxonomy",
             len(cleaned), with_wiki, with_gbif)


if __name__ == "__main__":
    main()
