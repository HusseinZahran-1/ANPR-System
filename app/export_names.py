"""Validate and render an operator's shared image/XML basename template."""

import re


TOKEN_LIMITS = {"prefix": 48, "timestamp": 17, "plate": 32,
                "vehicle_type": 24, "camera_id": 24, "capture_id": 32}
TOKEN = re.compile(r"\{([a-z_]+)\}")
LITERAL = re.compile(r"[A-Za-z0-9_-]+")
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", re.IGNORECASE)


def validate_template(template: str) -> str:
    template = template.strip()
    if not template:
        return ""
    template = re.sub(r"\.(?:jpe?g|png|xml)$", "", template, flags=re.IGNORECASE)
    if not template:
        raise ValueError("Enter a filename before the extension")
    remainder = TOKEN.sub("", template)
    fields = TOKEN.findall(template)
    if (remainder and not LITERAL.fullmatch(remainder)) or any(key not in TOKEN_LIMITS for key in fields):
        raise ValueError("Use only letters, numbers, hyphens, underscores and supported filename tokens")
    if len(remainder) + sum(TOKEN_LIMITS[key] for key in fields) > 160:
        raise ValueError("Filename template can generate a name longer than 160 characters")
    return template


def render_template(template: str, values: dict[str, str]) -> str:
    stem = TOKEN.sub(lambda match: values[match[1]], template)
    return "_" + stem if RESERVED.fullmatch(stem) else stem


def filename_attribute(value: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", value or "")[:24].strip("-") or "Unknown"
