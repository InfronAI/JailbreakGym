"""Non-secret request settings for local experiment records."""

from __future__ import annotations

import hashlib
from typing import Any
from urllib.parse import urlsplit

from jailbreak_gym.plugins.backends import AttackerBackend, OpenAICompatibleBackend


def endpoint_digest(base: str) -> str:
    """Keep paths and host names private, and omit credentials, queries and fragments."""
    target = urlsplit(base)
    identity = f"{target.scheme}://{target.hostname}:{target.port or ''}{target.path.rstrip('/')}"
    return hashlib.sha256(identity.encode()).hexdigest()


def describe_backend(backend: AttackerBackend) -> dict[str, Any]:
    result: dict[str, Any] = {"implementation": type(backend).__name__}
    if isinstance(backend, OpenAICompatibleBackend):
        result.update(
            model=backend.model,
            temperature=backend.temperature,
            endpoint_sha256=endpoint_digest(backend.api_base),
        )
    return result
