"""Small security helpers. INTERNAL—change only with a security review."""
from __future__ import annotations

import ipaddress
import secrets
import socket
from urllib.parse import urlparse
from fastapi import Header, HTTPException
import config


def require_company_key(x_api_key: str = Header(default="")) -> None:
    if not secrets.compare_digest(x_api_key, config.COMPANY_API_KEY):
        raise HTTPException(401, "Invalid API key")


def require_admin_key(x_api_key: str = Header(default="")) -> None:
    if not secrets.compare_digest(x_api_key, config.ADMIN_API_KEY):
        raise HTTPException(401, "Invalid admin API key")


def new_token() -> str:
    return secrets.token_urlsafe(32)


def validate_callback_url(url: str | None) -> str | None:
    """Reject credentials, non-HTTPS production URLs, and private-network SSRF targets."""
    if not url:
        return None
    parsed = urlparse(url)
    allowed_schemes = {"https"} | ({"http"} if config.DEV_MODE else set())
    if parsed.scheme not in allowed_schemes or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Callback URL is not allowed")
    try:
        for info in socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)):
            ip = ipaddress.ip_address(info[4][0])
            if not config.DEV_MODE and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved):
                raise ValueError("Callback URL resolves to a private address")
    except socket.gaierror as exc:
        raise ValueError("Callback host could not be resolved") from exc
    return url
