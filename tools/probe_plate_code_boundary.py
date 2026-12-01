"""Development-only numeric split proposal using ordered OCR emission centers.

The proposal is not used by the runtime. CTC centers are approximate and must
be validated against visually checked boundaries before enabling this approach.
"""

import math
from statistics import median


def propose_boundary(text: str, tokens: list[dict]) -> int | None:
    """Return a 1- or 2-digit prefix length when one gap clearly dominates."""
    if len(text) not in (5, 6) or not text.isascii() or not text.isdecimal():
        return None
    if "".join(str(token.get("character", "")) for token in tokens) != text:
        return None
    if len(tokens) != len(text):
        return None
    try:
        centers = [float(token["source_x_center"]) for token in tokens]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(center) for center in centers):
        return None
    gaps = [right - left for left, right in zip(centers, centers[1:])]
    if min(gaps) <= 0:
        return None
    strongest = max(range(len(gaps)), key=gaps.__getitem__)
    cut = strongest + 1
    if cut not in (1, 2) or len(text) - cut > 5:
        return None
    other_gaps = gaps[:strongest] + gaps[strongest + 1:]
    if gaps[strongest] < 1.75 * median(other_gaps) or gaps[strongest] < 1.4 * max(other_gaps):
        return None
    return cut
