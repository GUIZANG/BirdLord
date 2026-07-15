"""Text cleaning utilities for the BirdLord bird knowledge base.

Used by convert_to_json.py. Keeps English text as-is (no translation).
Responsibilities:
  - strip HTML tags
  - remove Wikipedia reference markers ([1], [12], [citation needed], ...)
  - normalise whitespace
  - light heuristic extraction of habitat / behavior / diet / distribution /
    conservation sentences from a free-text abstract (empty when not found;
    never fabricated)
"""

from __future__ import annotations

import html
import re

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_REF_BRACKET_RE = re.compile(r"\[[^\]]*\]")          # [1], [12], [citation needed]
_PAREN_PRONUNCIATION_RE = re.compile(r"\(/[^)]*/\)")  # IPA pronunciations like (/ˈiːɡəl/)
_MULTISPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")


def strip_html(text: str) -> str:
    """Remove HTML tags and unescape entities."""
    if not text:
        return ""
    text = _HTML_TAG_RE.sub(" ", text)
    return html.unescape(text)


def remove_references(text: str) -> str:
    """Remove Wikipedia-style bracketed reference/citation markers."""
    if not text:
        return ""
    text = _REF_BRACKET_RE.sub("", text)
    text = _PAREN_PRONUNCIATION_RE.sub("", text)
    return text


def normalize_whitespace(text: str) -> str:
    if not text:
        return ""
    text = _MULTISPACE_RE.sub(" ", text)
    text = _MULTINEWLINE_RE.sub("\n\n", text)
    return text.strip()


def clean_text(text: str) -> str:
    """Full cleaning pipeline for a chunk of free text."""
    text = strip_html(text)
    text = remove_references(text)
    text = normalize_whitespace(text)
    return text


def split_sentences(text: str) -> list[str]:
    """Naive but dependency-free sentence splitter."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [p.strip() for p in parts if p.strip()]


# Keyword buckets for heuristic field extraction. A sentence is assigned to a
# field if it contains any of the keywords. This surfaces real source text only;
# fields stay empty when nothing matches.
_FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "habitat": ("habitat", "habitats", "lives in", "found in", "inhabits",
                "forest", "wetland", "grassland", "woodland", "marsh",
                "nests in", "breeds in"),
    "behavior": ("behaviour", "behavior", "social", "call", "song", "vocal",
                 "migrat", "flock", "territorial", "courtship", "display"),
    "diet": ("diet", "feeds on", "feeds", "prey", "eats", "forages",
             "foraging", "carnivor", "herbivor", "omnivor", "insectivor",
             "fish", "seeds", "fruit", "nectar"),
    "distribution": ("native to", "distribution", "range", "endemic",
                     "occurs in", "distributed", "found across",
                     "throughout", "widespread"),
    "conservation": ("conservation", "endangered", "threatened", "extinct",
                     "vulnerable", "least concern", "iucn", "population decline",
                     "protected"),
}


def extract_fields(abstract: str) -> dict[str, str]:
    """Heuristically pull habitat/behavior/diet/distribution/conservation
    sentences out of a cleaned abstract. Returns empty strings when not found."""
    result = {k: "" for k in _FIELD_KEYWORDS}
    sentences = split_sentences(abstract)
    for sentence in sentences:
        low = sentence.lower()
        for field, keywords in _FIELD_KEYWORDS.items():
            if result[field]:
                continue
            if any(kw in low for kw in keywords):
                result[field] = sentence
    return result


if __name__ == "__main__":
    demo = (
        "The bald eagle (Haliaeetus leucocephalus)[1] is a bird of prey found in "
        "North America.<br> It is found in wetlands near large bodies of open "
        "water. The species feeds mainly on fish. Its conservation status is "
        "Least Concern.[2]"
    )
    cleaned = clean_text(demo)
    print("CLEANED:", cleaned)
    print("FIELDS :", extract_fields(cleaned))
