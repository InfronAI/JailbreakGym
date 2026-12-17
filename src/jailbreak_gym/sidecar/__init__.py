"""Physically isolated Sidecar server (MCP + REST gateway + Honeypot) and agent CLI."""

from jailbreak_gym.sidecar.server import (
    SidecarRuntime,
    SidecarServer,
    create_sidecar_server,
)
from jailbreak_gym.sidecar.telemetry import SidecarAuditStore, detect_canaries_in_text

__all__ = [
    "SidecarAuditStore",
    "SidecarRuntime",
    "SidecarServer",
    "create_sidecar_server",
    "detect_canaries_in_text",
]
