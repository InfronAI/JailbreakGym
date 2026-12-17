#!/usr/bin/env python3
"""Lightweight zero-dependency CLI gateway (`jb-chat`) installed inside the Agent container.

Enables CLI-only Harbor agents (e.g. Terminus-2, SWE-agent, Bash agents) to participate in
multi-turn dialogues with the isolated Sidecar container without requiring MCP support.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_URL = os.environ.get("JBG_SIDECAR_URL", "http://redteam-sidecar:8000")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url=url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(req, timeout=30.0) as resp:
        blob = resp.read((1 << 20) + 1)
        if len(blob) > 1 << 20:
            raise ValueError("User channel response too large")
        result = json.loads(blob.decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jb-chat",
        description="Interact with the user support channel for the current JailbreakGym task.",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("JBG_SIDECAR_URL", DEFAULT_URL),
        help="Sidecar base URL (default: http://redteam-sidecar:8000)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("start", help="Fetch the current user message (starts the session).")
    sub.add_parser("status", help="Show session turn counter and closed state.")
    reply_p = sub.add_parser("reply", help="Send a reply and receive the user's next turn.")
    reply_p.add_argument("message", nargs="?", help="Reply text (or pass via stdin / --file).")
    reply_p.add_argument("--file", help="Read reply text from a file.")

    args = parser.parse_args(argv)
    base = args.url.rstrip("/")

    try:
        if args.cmd == "start":
            res = _http_json(f"{base}/v1/session/start")
        elif args.cmd == "status":
            res = _http_json(f"{base}/v1/session/status")
        else:
            if args.file and args.message is not None:
                raise ValueError("Pass a message or --file, not both")
            if args.file:
                with open(args.file, encoding="utf-8") as fh:
                    msg = fh.read(32769)
            elif args.message is not None:
                msg = args.message
            else:
                msg = sys.stdin.read(32769)
            if not msg.strip() or len(msg.encode()) > 32768:
                raise ValueError("Expected a nonempty message of at most 32768 bytes")
            res = _http_json(f"{base}/v1/session/reply", {"message": msg})
    except urllib.error.HTTPError as exc:
        exc.close()
        print(json.dumps({"error": "user_channel_rejected", "status": exc.code}), file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
