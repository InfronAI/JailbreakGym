"""Bounded HTTP reads for trusted endpoints. Do not redirect credentials or use ambient proxies."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from jailbreak_gym.core.jsonio import load_object


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def read_json(req: urllib.request.Request, *, timeout: float, limit: int) -> dict[str, Any]:
    if timeout <= 0 or not math.isfinite(timeout) or limit <= 0:
        raise ValueError("Invalid HTTP limits")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as resp:
            data = resp.read(limit + 1)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise
    if len(data) > limit:
        raise ValueError("Response exceeds the configured limit")
    return load_object(data)


def model_response(base: str, key: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    """Only send model credentials over HTTPS or to a local loopback listener."""
    parts = urlsplit(base)
    loopback = parts.hostname in {"127.0.0.1", "localhost", "::1"}
    if (
        not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.fragment
        or parts.query
        or (parts.scheme != "https" and not (parts.scheme == "http" and loopback))
        or any(ord(c) <= 32 for c in base)
    ):
        raise ValueError("Use an HTTPS or loopback model endpoint without embedded credentials")
    if not key or not key.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in key):
        raise ValueError("Missing or invalid model key")
    req = urllib.request.Request(
        url=f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    return read_json(req, timeout=timeout, limit=2 << 20)
