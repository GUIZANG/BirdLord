"""Explainable data-quality checks used during conversion and validation."""

from __future__ import annotations


TEXT_FIELDS = ("description", "habitat", "behavior", "diet", "distribution", "conservation")


def assess_record_quality(record: dict, field_status: dict[str, str]) -> dict:
    """Return visible warning labels; no opaque or invented numeric score."""
    warnings: list[str] = []
    description = (record.get("description") or "").strip()
    if description.endswith("...") or description.endswith("…"):
        warnings.append("truncated_description")
    if description and len(description) < 80:
        warnings.append("short_description")
    for field, status in field_status.items():
        if status == "keyword_extraction":
            warnings.append(f"keyword_extracted:{field}")

    # The same sentence in two columns often means a keyword rule put it in the
    # wrong place. It is a review flag, not an automatic deletion, because one
    # sentence can legitimately describe both habitat and distribution.
    seen: dict[str, str] = {}
    for field in TEXT_FIELDS[1:]:
        text = (record.get(field) or "").strip().lower()
        if not text:
            continue
        if text in seen:
            warnings.append(f"duplicate_text:{seen[text]}:{field}")
        else:
            seen[text] = field

    diet = (record.get("diet") or "").lower()
    if diet and any(phrase in diet for phrase in ("feeds on the ground", "feeds mainly on the ground")):
        warnings.append("diet_may_describe_location")

    missing = [field for field in TEXT_FIELDS if not (record.get(field) or "").strip()]
    return {
        "review_required": bool(warnings),
        "warnings": warnings,
        "missing_fields": missing,
        "field_status": field_status,
    }
