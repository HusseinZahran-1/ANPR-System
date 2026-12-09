"""Recognize direct same-machine requests without trusting proxy headers."""

from ipaddress import ip_address
from urllib.parse import urlsplit

from fastapi import Request


def is_direct_loopback(request: Request) -> bool:
    if not request.client or request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
        return False
    if any(header == "forwarded" or header.startswith("x-forwarded-") for header in request.headers):
        return False
    try:
        hostname = request.url.hostname
        if not ip_address(request.client.host).is_loopback:
            return False
        if hostname != "localhost" and not ip_address(hostname or "").is_loopback:
            return False
        origin = request.headers.get("origin")
        if origin:
            source = urlsplit(origin)
            return (source.scheme, source.netloc.lower()) == (request.url.scheme, request.url.netloc.lower())
        return True
    except ValueError:
        return False
