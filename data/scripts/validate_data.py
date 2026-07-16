"""Validate the cleaned bird knowledge base against the data-quality rules.

Checks (per the data-layer spec):
  - schema conformance (required keys, taxonomy sub-dict, source list)
  - no empty descriptions
  - no leftover HTML tags
  - no Wikipedia reference markers ([1], [12], [citation needed], ...)
  - no duplicate species (by scientific name)
  - English-only text (heuristic non-English detection)
  - field coverage report

Exit code is non-zero if any hard check fails, so it can gate a pipeline.

Run:
    python validate_data.py
    python data/scripts/validate_data.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # -> data/
CLEAN_FILE = BASE_DIR / "processed" / "birds_clean.json"

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
log = logging.getLogger("validate")

REQUIRED_KEYS = {
    "name", "scientific_name", "taxonomy", "description", "habitat", "behavior",
    "diet", "distribution", "conservation", "source",
}
TEXT_FIELDS = ("description", "habitat", "behavior", "diet",
               "distribution", "conservation")

HTML_RE = re.compile(r"<[^>]+>")
REF_RE = re.compile(r"\[\d+\]|\[citation needed\]", re.IGNORECASE)

# quick non-English sniff: accented chars common in es/pt/fr/de + a few stopwords
NON_ASCII_RE = re.compile(r"[áéíóúñ¿¡àâçèêëîïôûùüßäö]", re.IGNORECASE)
NON_EN_WORDS = {
    "el", "la", "los", "las", "una", "que", "con", "para", "por", "muy",
    "und", "der", "die", "das", "les", "des", "avec",
}


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def looks_non_english(text: str) -> bool:
    """Flag genuinely non-English text without tripping on accented place names.

    Accented characters alone (e.g. "Yucatán", "Mérida" inside English text) are
    NOT enough; we require non-English function words as the real signal."""
    if not text:
        return False
    # unicode-aware tokenisation so accented place names stay whole
    # ("Paraíba" -> one token, not "para" + "ba"). Keep original case: real
    # Spanish/French articles are lowercase mid-sentence ("la", "el"), whereas
    # capitalised particles are proper nouns ("Sagua La Grande") -> not a signal.
    tokens = re.findall(r"[^\W\d_]+", text, re.UNICODE)
    lowercase_words = {t for t in tokens if t.islower()}
    stopword_hits = len(lowercase_words & NON_EN_WORDS)
    if stopword_hits >= 2:
        return True
    # a single non-English stopword only counts if accents are also present
    return stopword_hits >= 1 and bool(NON_ASCII_RE.search(text))


def validate(records: list[dict]) -> Report:
    r = Report()
    log.info("validating %d records from %s", len(records), CLEAN_FILE.name)

    seen: dict[str, int] = {}
    counts = {f: 0 for f in TEXT_FIELDS}
    counts["taxonomy.family"] = 0
    counts["taxonomy.order"] = 0
    counts["image"] = 0

    html_hits, ref_hits, non_en_hits, empty_desc = [], [], [], []

    for i, rec in enumerate(records):
        tag = rec.get("scientific_name") or f"#{i}"

        # --- schema ---
        missing = REQUIRED_KEYS - rec.keys()
        if missing:
            r.err(f"[{tag}] missing keys: {sorted(missing)}")
        if not isinstance(rec.get("taxonomy"), dict):
            r.err(f"[{tag}] taxonomy is not an object")
        if not isinstance(rec.get("source"), list) or not rec.get("source"):
            r.err(f"[{tag}] source must be a non-empty list")

        # --- duplicates ---
        sci = (rec.get("scientific_name") or "").strip().lower()
        if sci:
            seen[sci] = seen.get(sci, 0) + 1

        # --- empty description ---
        if not (rec.get("description") or "").strip():
            empty_desc.append(tag)

        # --- per text-field checks ---
        for f in TEXT_FIELDS:
            val = rec.get(f) or ""
            if val:
                counts[f] += 1
                if HTML_RE.search(val):
                    html_hits.append((tag, f))
                if REF_RE.search(val):
                    ref_hits.append((tag, f))
                if looks_non_english(val):
                    non_en_hits.append((tag, f, val[:50]))

        tax = rec.get("taxonomy") or {}
        if tax.get("family"):
            counts["taxonomy.family"] += 1
        if tax.get("order"):
            counts["taxonomy.order"] += 1
        if rec.get("image"):
            counts["image"] += 1

    # --- aggregate results ---
    dups = {k: v for k, v in seen.items() if v > 1}
    if dups:
        r.err(f"duplicate scientific names: {dups}")
    if empty_desc:
        r.err(f"{len(empty_desc)} records with empty description, e.g. {empty_desc[:5]}")
    if html_hits:
        r.err(f"{len(html_hits)} fields still contain HTML, e.g. {html_hits[:5]}")
    if ref_hits:
        r.err(f"{len(ref_hits)} fields still contain reference markers, e.g. {ref_hits[:5]}")
    if non_en_hits:
        r.warn(f"{len(non_en_hits)} fields look non-English, e.g. {non_en_hits[:5]}")

    # --- coverage report ---
    n = len(records) or 1
    log.info("--- field coverage ---")
    for f, c in counts.items():
        log.info("  %-18s %4d / %d  (%.0f%%)", f, c, n, 100 * c / n)

    return r


def main() -> int:
    if not CLEAN_FILE.exists():
        log.error("missing %s -- run convert_to_json.py first", CLEAN_FILE)
        return 2
    records = json.loads(CLEAN_FILE.read_text(encoding="utf-8"))

    report = validate(records)

    print()
    if report.warnings:
        log.warning("=== %d warning(s) ===", len(report.warnings))
        for w in report.warnings:
            log.warning("  ! %s", w)
    if report.errors:
        log.error("=== %d error(s) ===", len(report.errors))
        for e in report.errors:
            log.error("  x %s", e)
        log.error("VALIDATION FAILED")
        return 1

    log.info("=== VALIDATION PASSED (no hard errors) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
