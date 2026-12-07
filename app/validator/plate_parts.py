"""Separate recognized text using explicit syntax and local format assumptions.

This is presentation metadata, not another OCR prediction or country evidence.
Numeric strings with more than one possible boundary remain unresolved.
"""
from __future__ import annotations

import re
from math import isfinite
from statistics import median

from .jordanian_validator import normalize_text
from .rules import GOV_CODES


def split_plate_text(text: str) -> dict:
    full = normalize_text(text)
    result = {
        "full_text": full,
        "plate_code": None,
        "plate_number": None,
        "split_basis": "unresolved",
        "requires_human_review": True,
    }
    if not isinstance(text, str):
        return result
    # Preserve an explicit boundary before the normalizer removes separators.
    explicit = re.fullmatch(r"\s*([0-9]{1,2})\s*[-/\u2013\u2014]\s*([0-9]{1,5})\s*", text)
    authority = re.fullmatch(r"(" + "|".join(GOV_CODES) + r")([0-9]{1,6})", full)
    if explicit:
        code, number = explicit.groups()
        basis = "explicit_separator"
    elif authority:
        code, number = authority.groups()
        basis = "recognized_authority_prefix"
    elif re.fullmatch(r"[0-9]{7}", full):
        # Unique 2+5 boundary under the project's 1-2 code / 1-5 number model.
        # This assumption does not establish that the plate is Jordanian.
        code, number = full[:2], full[2:]
        basis = "numeric_2_plus_5_assumption"
    else:
        return result
    result.update(plate_code=code, plate_number=number, split_basis=basis)
    return result


def propose_boundary(text: str, tokens: list[dict]) -> int | None:
    """Find a dominant gap between CTC emissions for a short numeric reading."""
    if len(text) not in (5, 6) or not text.isascii() or not text.isdecimal():
        return None
    if len(tokens) != len(text) or "".join(str(token.get("character", "")) for token in tokens) != text:
        return None
    try:
        centers = [float(token["source_x_center"]) for token in tokens]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(isfinite(center) for center in centers):
        return None
    gaps = [right - left for left, right in zip(centers, centers[1:])]
    if min(gaps) <= 0:
        return None
    strongest = max(range(len(gaps)), key=gaps.__getitem__)
    cut = strongest + 1
    if cut not in (1, 2):
        return None
    other_gaps = gaps[:strongest] + gaps[strongest + 1:]
    if gaps[strongest] < 1.75 * median(other_gaps) or gaps[strongest] < 1.4 * max(other_gaps):
        return None
    return cut


def suggest_visual_parts(parts: dict, tokens: list[dict]) -> dict:
    if parts["split_basis"] != "unresolved":
        return parts
    full = parts["full_text"]
    cut = propose_boundary(full, tokens)
    if cut is None:
        return parts
    return {**parts, "plate_code": full[:cut], "plate_number": full[cut:],
            "split_basis": "visual_ctc_gap", "requires_human_review": True}
