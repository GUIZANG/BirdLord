"""Merge raw Wikidata / GBIF data into unified bird JSON for the RAG layer.

Reads:
    data/raw/wikidata/birds_wikidata.json   (name, scientific name, image, description)
    data/raw/gbif/<scientific_name>.json     (taxonomy + English descriptive sections)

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
from urllib.parse import quote

from clean_data import clean_text, extract_fields_with_methods
from data_quality import assess_record_quality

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


def load_json(path: Path, *, warn_missing: bool = True):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if warn_missing or path.exists():
            log.warning("could not read %s: %s", path, exc)
        return None


def source_ref(provider: str, url: str, method: str) -> dict[str, str]:
    return {"provider": provider, "url": url, "method": method}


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
        wikidata_url = f"https://www.wikidata.org/wiki/{sp.get('id', '')}" if sp.get("id") else ""
        wiki_title = (sp.get("wiki_title") or name).replace(" ", "_")
        wikipedia_url = f"https://en.wikipedia.org/wiki/{quote(wiki_title)}"
        provenance: dict[str, list[dict[str, str]]] = {
            "name": [source_ref("Wikidata", wikidata_url, "direct_source")],
            "scientific_name": [source_ref("Wikidata", wikidata_url, "direct_source")],
            "image": [source_ref("Wikidata", wikidata_url, "direct_source")],
        }
        field_status = {field: "missing" for field in (
            "description", "habitat", "behavior", "diet", "distribution", "conservation", "taxonomy"
        )}

        # --- description: prefer the full Wikipedia paragraph, else Wikidata one-liner ---
        description = clean_text(sp.get("description", ""))
        if description:
            provenance["description"] = [source_ref("Wikidata", wikidata_url, "source_summary")]
            field_status["description"] = "source_summary"
        habitat = behavior = diet = distribution = conservation = ""

        wiki = load_json(WIKIPEDIA_DIR / f"{safe_filename(sci)}.json", warn_missing=False)
        if wiki and wiki.get("text"):
            full = clean_text(wiki["text"])
            if full:
                description = full
                # heuristic split of the paragraph into schema fields (empty if absent)
                provenance["description"] = [source_ref("Wikipedia", wikipedia_url, "direct_source")]
                field_status["description"] = "direct_source"
                fields = extract_fields_with_methods(full)
                habitat = fields["habitat"]["text"]
                behavior = fields["behavior"]["text"]
                diet = fields["diet"]["text"]
                distribution = fields["distribution"]["text"]
                conservation = fields["conservation"]["text"]
                for field in ("habitat", "behavior", "diet", "distribution", "conservation"):
                    if fields[field]["text"]:
                        provenance[field] = [source_ref("Wikipedia", wikipedia_url, fields[field]["method"])]
                        field_status[field] = fields[field]["method"]
                sources.append("Wikipedia")

        # --- GBIF taxonomy + English descriptive sections (fills gaps only) ---
        family = order = ""
        gbif = load_json(GBIF_DIR / f"{safe_filename(sci)}.json")
        if gbif:
            family = gbif.get("family", "") or ""
            order = gbif.get("order", "") or ""
            sections = gbif.get("sections", {}) or {}
            gbif_url = f"https://www.gbif.org/species/{gbif.get('usageKey')}" if gbif.get("usageKey") else ""
            if family or order:
                provenance["taxonomy"] = [source_ref("GBIF", gbif_url, "direct_source")]
                field_status["taxonomy"] = "direct_source"
            current_values = {
                "habitat": habitat,
                "behavior": behavior,
                "diet": diet,
                "distribution": distribution,
                "conservation": conservation,
            }
            for field, current in current_values.items():
                direct_text = clean_text(sections.get(field, ""))
                # A source's dedicated field is stronger evidence than a field
                # guessed from keywords in a general paragraph.
                if direct_text and field_status[field] != "direct_source":
                    current_values[field] = direct_text
                    provenance[field] = [source_ref("GBIF", gbif_url, "direct_source")]
                    field_status[field] = "direct_source"
            habitat = current_values["habitat"]
            behavior = current_values["behavior"]
            diet = current_values["diet"]
            distribution = current_values["distribution"]
            conservation = current_values["conservation"]
            if family or order:
                sources.append("GBIF")

        record = {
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
            "provenance": provenance,
        }
        record["quality"] = assess_record_quality(record, field_status)
        records.append(record)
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

    with_gbif = sum(1 for r in cleaned if "GBIF" in r["source"])
    with_sections = sum(
        1 for r in cleaned
        if any(r[f] for f in ("habitat", "behavior", "diet", "distribution", "conservation"))
    )
    log.info("clean set: %d total | %d w/ GBIF taxonomy | %d w/ >=1 descriptive section",
             len(cleaned), with_gbif, with_sections)


if __name__ == "__main__":
    main()
