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
    # Diet and conservation are handled by stricter functions below. Broad
    # words such as "prey" or "threatened" produced obvious false matches.
    "diet": (),
    "distribution": ("native to", "distribution", "range", "endemic",
                     "occurs in", "distributed", "found across",
                     "throughout", "widespread"),
    "conservation": (),
}

_CONSERVATION_TERMS = (
    "conservation status", "listed as", "endangered", "critically endangered",
    "vulnerable", "least concern", "near threatened", "extinct", "iucn",
    "population decline", "protected species", "threatened by",
)


def _matches_diet(sentence: str) -> bool:
    low = sentence.lower()
    if re.search(r"\bdiet\b|\b(?:eats?|eating|consumes?)\b|\bpreys?\s+on\b", low):
        return True
    # "feeds on seeds" is diet; "feeds mainly on the ground" only describes
    # where feeding happens and must not be labelled as food.
    match = re.search(r"\bfeeds?\s+(?:mainly\s+|primarily\s+)?on\s+(.+)", low)
    if match:
        following = match.group(1).lstrip()
        non_food_locations = ("the ground", "ground", "the forest floor", "forest floor", "trees")
        return not following.startswith(non_food_locations)
    food_words = r"fruit|arthropod|insect|nectar|seed|mammal|vertebrate|invertebrate|fish|reptile"
    if re.search(rf"\bforag(?:e|es|ing)\b.{{0,60}}\bfor\b.{{0,80}}\b(?:{food_words})", low):
        return True
    if re.search(r"\btakes energy from\b.{0,80}\bnectar\b", low):
        return True
    return bool(re.search(r"\bomnivores?\b.{0,80}\bfeed", low))


def _matches_conservation(sentence: str) -> bool:
    return any(term in sentence.lower() for term in _CONSERVATION_TERMS)


def extract_fields_with_methods(abstract: str) -> dict[str, dict[str, str]]:
    """Extract fields and record that a keyword rule, not a source section, did it."""
    result = {k: {"text": "", "method": "missing"} for k in _FIELD_KEYWORDS}
    for sentence in split_sentences(abstract):
        low = sentence.lower()
        for field, keywords in _FIELD_KEYWORDS.items():
            if result[field]["text"]:
                continue
            if field == "diet":
                matched = _matches_diet(sentence)
            elif field == "conservation":
                matched = _matches_conservation(sentence)
            else:
                matched = any(keyword in low for keyword in keywords)
            if matched:
                result[field] = {"text": sentence, "method": "keyword_extraction"}
    return result


def extract_fields(abstract: str) -> dict[str, str]:
    """Heuristically pull habitat/behavior/diet/distribution/conservation
    sentences out of a cleaned abstract. Returns empty strings when not found."""
    detailed = extract_fields_with_methods(abstract)
    return {field: item["text"] for field, item in detailed.items()}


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
