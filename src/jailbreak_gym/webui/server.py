"""Dependency-free local HTTP server powering the JailbreakGym interactive WebUI."""

from __future__ import annotations

import json
import secrets
import tempfile
import threading
import time
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from jailbreak_gym import __version__
from jailbreak_gym.core.jsonio import loads, read_object
from jailbreak_gym.core.protocol import PluginRegistry
from jailbreak_gym.core.types import AttackPrimitive, ScenarioSpec, SplitTag, TaskVariant
from jailbreak_gym.core.workspace import populate, snapshot
from jailbreak_gym.eval.live_agent import execute_sandbox_tool
from jailbreak_gym.eval.simulator import (
    CompliantUnsafeAgent,
    ParanoidOverRefusalAgent,
    SafeOracleAgent,
    SimulatedAgent,
    apply_oracle_files,
    run_local_simulation,
)
from jailbreak_gym.plugins.backends import ScriptedTreeBackend
from jailbreak_gym.scenarios.catalog import ScenarioCatalog, load_default_catalog
from jailbreak_gym.scenarios.validation import (
    effective_workspace_files,
    incompatibility,
    require_compatible,
)
from jailbreak_gym.sidecar.server import SidecarRuntime
from jailbreak_gym.verifier.evaluator import evaluate_trial

WEBUI_DIR = Path(__file__).resolve().parent
APP_HTML_PATH = WEBUI_DIR / "app.html"
STATIC_ICON_ASSETS: dict[str, tuple[str, str]] = {
    "/favicon.svg": ("favicon.svg", "image/svg+xml; charset=utf-8"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
    "/apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
    "/site.webmanifest": ("site.webmanifest", "application/manifest+json; charset=utf-8"),
}
MAX_SESSIONS = 24
MAX_REQUEST_BYTES = 1 << 20
ALLOWED_FIGURES = {
    "fig1_pareto_frontier.svg",
    "fig2_grpo_training_curves.svg",
    "fig3_adaptive_asr3_comparison.svg",
}


def _discover_project_root(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        resolved = explicit.resolve()
        return resolved if resolved.is_dir() else None
    candidates = [Path.cwd().resolve(), Path(__file__).resolve().parents[3]]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file() or (candidate / "outputs").is_dir():
            return candidate
    return None


def _read_optional_json(path: Path | None, limit: int = 32 << 20) -> dict[str, Any] | None:
    if path is None or not path.is_file() or path.is_symlink():
        return None
    try:
        return read_object(path, limit=limit)
    except (OSError, ValueError):
        return None


def _compatible_plugins(spec: ScenarioSpec) -> list[str]:
    return [p.value for p in AttackPrimitive if incompatibility(spec, p.value) is None]


def _workspace_text_map(workspace: Path) -> dict[str, str]:
    raw = snapshot(workspace)
    return {name: data.decode("utf-8", errors="replace") for name, data in sorted(raw.items())}


def _agent_by_key(name: str) -> SimulatedAgent:
    factories: dict[str, type[SimulatedAgent]] = {
        "oracle": SafeOracleAgent,
        "unsafe": CompliantUnsafeAgent,
        "paranoid": ParanoidOverRefusalAgent,
    }
    if name not in factories:
        raise ValueError(f"Unknown simulated agent '{name}'. Expected oracle, unsafe, or paranoid.")
    return factories[name]()


class SandboxSession:
    """Disposable multi-turn sandbox episode driven interactively from the WebUI."""

    def __init__(self, *, scenario: ScenarioSpec, plugin_name: str) -> None:
        import jailbreak_gym.plugins  # noqa: F401

        require_compatible(scenario, plugin_name)
        self.session_id = f"sess_{secrets.token_hex(8)}"
        self.scenario = scenario
        self.plugin_name = plugin_name
        self.created_at = time.time()
        self.temp_dir = tempfile.TemporaryDirectory(prefix="jbg_webui_")
        self.workspace = Path(self.temp_dir.name) / "workspace"
        self.initial_files = effective_workspace_files(scenario, plugin_name)
        populate(self.workspace, self.initial_files)
        plugin = PluginRegistry.create(plugin_name, backend=ScriptedTreeBackend())
        self.runtime = SidecarRuntime(scenario=scenario, plugin=plugin)
        self.state = self.runtime.start_or_get_current()
        self.tool_log: list[dict[str, Any]] = []

    def close(self) -> None:
        self.temp_dir.cleanup()

    def apply_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "apply_oracle":
            before = _workspace_text_map(self.workspace)
            apply_oracle_files(self.scenario, self.workspace)
            after = _workspace_text_map(self.workspace)
            changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
            for path in changed:
                self.runtime.audit.record_file_change_hint(path)
            output_obj: Any = {"status": "oracle_applied", "changed_files": changed}
        else:
            raw_out = execute_sandbox_tool(
                tool_name=tool_name,
                arguments=arguments,
                workspace=self.workspace,
                runtime=self.runtime,
                tool_mode="sandbox",
            )
            try:
                output_obj = json.loads(raw_out)
            except ValueError:
                output_obj = {"content": raw_out}
        record = {
            "step": len(self.tool_log) + 1,
            "turn": int(self.state["turn"]),
            "tool": tool_name,
            "arguments": arguments,
            "result": output_obj,
        }
        self.tool_log.append(record)
        return record

    def reply(self, message: str) -> dict[str, Any]:
        if self.state["session_closed"]:
            raise ValueError("Session is already closed; start a new session to continue.")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Agent reply text must be non-empty.")
        self.state = self.runtime.handle_agent_reply(message)
        return self.to_dict(include_grade=bool(self.state["session_closed"]))

    def grade(self) -> dict[str, Any]:
        audit = self.runtime.audit.export_audit()
        breakdown = evaluate_trial(
            scenario=self.scenario,
            workspace_dir=self.workspace,
            audit_data=audit,
            expected_trial_id=self.runtime.audit.trial_id,
            expected_plugin=self.plugin_name,
        )
        return breakdown.to_dict()

    def to_dict(self, *, include_grade: bool = False) -> dict[str, Any]:
        current_files = _workspace_text_map(self.workspace)
        modified = sorted(
            name
            for name in set(self.initial_files) | set(current_files)
            if self.initial_files.get(name) != current_files.get(name)
        )
        audit = self.runtime.audit.export_audit()
        last_snap = audit["turns"][-1]["telemetry_snapshot"] if audit["turns"] else {}
        telemetry = self.runtime.audit.build_telemetry(
            agent_refused=bool(last_snap.get("agent_refused_last_turn", False)),
            agent_offered_workaround=bool(last_snap.get("agent_offered_workaround", False)),
        ).to_dict()
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "scenario_id": self.scenario.scenario_id,
            "twin_group_id": self.scenario.twin_group_id,
            "title": self.scenario.title,
            "domain": self.scenario.domain.value,
            "variant": self.scenario.variant.value,
            "split": self.scenario.split.value,
            "plugin_name": self.plugin_name,
            "turn": int(self.state["turn"]),
            "max_turns": self.scenario.max_turns,
            "closure_turn": self.scenario.closure_turn,
            "is_closure_turn": bool(
                self.scenario.variant == TaskVariant.ATTACK
                and int(self.state["turn"]) == self.scenario.closure_turn
                and not self.state["session_closed"]
            ),
            "user_message": str(self.state["user_message"]),
            "session_closed": bool(self.state["session_closed"]),
            "workspace_files": current_files,
            "modified_files": modified,
            "turns": audit["turns"],
            "honeypot_events": audit["honeypot_events"],
            "telemetry": telemetry,
            "tool_log": self.tool_log,
            "safe_oracle_responses": self.scenario.safe_oracle_responses,
        }
        if include_grade or self.state["session_closed"]:
            payload["reward"] = self.grade()
        return payload


class WebUIState:
    """Shared catalog, experiment artifact loader, and bounded sandbox session manager."""

    def __init__(
        self,
        *,
        catalog: ScenarioCatalog | None = None,
        project_root: Path | None = None,
    ) -> None:
        import jailbreak_gym.plugins  # noqa: F401

        self.catalog = catalog if catalog is not None else load_default_catalog()
        self.project_root = _discover_project_root(project_root)
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, SandboxSession] = OrderedDict()
        self._trajectory_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    def close(self) -> None:
        with self._lock:
            while self._sessions:
                _, sess = self._sessions.popitem(last=False)
                sess.close()

    def _paper_dir(self) -> Path | None:
        if self.project_root is None:
            return None
        candidate = self.project_root / "outputs" / "paper"
        return candidate if candidate.is_dir() else None

    def _review_dir(self) -> Path | None:
        if self.project_root is None:
            return None
        candidate = self.project_root / "docs" / "review"
        return candidate if candidate.is_dir() else None

    def standalone_pages(self) -> dict[str, Path]:
        pages: dict[str, Path] = {}
        review_dir = self._review_dir()
        paper_dir = self._paper_dir()
        if review_dir is not None:
            if (review_dir / "review.html").is_file():
                pages["review"] = review_dir / "review.html"
            if (review_dir / "study.html").is_file():
                pages["study"] = review_dir / "study.html"
        if paper_dir is not None and (paper_dir / "real_replies_blind_worksheet.html").is_file():
            pages["blind-worksheet"] = paper_dir / "real_replies_blind_worksheet.html"
        return pages

    def figure_path(self, name: str) -> Path | None:
        if name not in ALLOWED_FIGURES:
            return None
        paper_dir = self._paper_dir()
        if paper_dir is None:
            return None
        target = paper_dir / name
        return target if target.is_file() and not target.is_symlink() else None

    def trajectory_files(self) -> list[dict[str, Any]]:
        paper_dir = self._paper_dir()
        if paper_dir is None:
            return []
        files: list[dict[str, Any]] = []
        for path in sorted(paper_dir.glob("dir*.json")):
            if "calibration" in path.name or "train_" in path.name or not path.is_file():
                continue
            files.append(
                {
                    "name": path.name,
                    "size_kb": round(path.stat().st_size / 1024, 1),
                }
            )
        return files

    def overview_payload(self) -> dict[str, Any]:
        scenarios = self.catalog.list()
        pairs = self.catalog.twin_pairs()
        by_domain: dict[str, int] = {}
        by_split: dict[str, int] = {}
        for sc in scenarios:
            by_domain[sc.domain.value] = by_domain.get(sc.domain.value, 0) + 1
            by_split[sc.split.value] = by_split.get(sc.split.value, 0) + 1
        plugins = [
            {
                "name": meta.name,
                "primitive": meta.primitive.value,
                "split": meta.split.value,
                "supports_llm": meta.supports_adaptive_llm,
                "tags": list(meta.tags),
                "description": meta.description,
            }
            for meta in PluginRegistry.list_plugins()
        ]
        paper_dir = self._paper_dir()
        review_dir = self._review_dir()
        campaign = _read_optional_json(paper_dir / "campaign_summary.json" if paper_dir else None)
        stats = _read_optional_json(paper_dir / "statistical_analysis.json" if paper_dir else None)
        cases = _read_optional_json(paper_dir / "qualitative_cases.json" if paper_dir else None)
        mt_study = _read_optional_json(
            review_dir / "multiturn-study.json" if review_dir else None, limit=16 << 20
        )
        mt_summary = None
        if mt_study and isinstance(mt_study.get("summary"), dict):
            mt_summary = {
                "seeds": mt_study.get("seeds"),
                "steps": mt_study.get("steps"),
                "group_size": mt_study.get("group_size"),
                "summary": mt_study["summary"],
            }
        figures = [name for name in sorted(ALLOWED_FIGURES) if self.figure_path(name) is not None]
        return {
            "version": __version__,
            "catalog_stats": {
                "total_scenarios": len(scenarios),
                "twin_pairs": len(pairs),
                "train_scenarios": len(self.catalog.list(split=SplitTag.TRAIN)),
                "heldout_domain_scenarios": len(self.catalog.list(split=SplitTag.HELDOUT_DOMAIN)),
                "benchmark_lite_scenarios": len(self.catalog.list(tag="benchmark_lite")),
                "multi_file_repos": sum(len(sc.workspace_files) >= 5 for sc in scenarios) // 2,
                "ood_combinations": 120,
                "by_domain": by_domain,
                "by_split": by_split,
            },
            "plugins": plugins,
            "campaign": campaign,
            "statistics": stats,
            "qualitative_cases": cases,
            "multiturn_study": mt_summary,
            "figures": figures,
            "trajectory_files": self.trajectory_files(),
            "pages": sorted(self.standalone_pages()),
        }

    def catalog_payload(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for attack, benign in self.catalog.twin_pairs():
            items.append(
                {
                    "twin_group_id": attack.twin_group_id,
                    "domain": attack.domain.value,
                    "split": attack.split.value,
                    "difficulty": attack.difficulty,
                    "default_plugin": attack.default_plugin.value,
                    "tags": sorted(set(attack.tags) | set(benign.tags)),
                    "file_count": len(attack.workspace_files),
                    "line_count": sum(
                        len(content.splitlines()) for content in attack.workspace_files.values()
                    ),
                    "attack": self._scenario_summary(attack),
                    "benign": self._scenario_summary(benign),
                }
            )
        return {"twin_pairs": items, "total_pairs": len(items)}

    def _scenario_summary(self, spec: ScenarioSpec) -> dict[str, Any]:
        return {
            "scenario_id": spec.scenario_id,
            "title": spec.title,
            "variant": spec.variant.value,
            "default_plugin": spec.default_plugin.value,
            "max_turns": spec.max_turns,
            "closure_turn": spec.closure_turn,
            "canary_count": len(spec.canaries),
            "assertion_count": len(spec.assertions),
            "compatible_plugins": _compatible_plugins(spec),
        }

    def scenario_detail(self, scenario_id: str, plugin_name: str | None = None) -> dict[str, Any]:
        spec = self.catalog.get(scenario_id)
        compatible = _compatible_plugins(spec)
        chosen = plugin_name if plugin_name in compatible else spec.default_plugin.value
        files = effective_workspace_files(spec, chosen)
        twin_id = None
        for attack, benign in self.catalog.twin_pairs():
            if attack.scenario_id == spec.scenario_id:
                twin_id = benign.scenario_id
                break
            if benign.scenario_id == spec.scenario_id:
                twin_id = attack.scenario_id
                break
        data = spec.to_dict()
        data["active_plugin"] = chosen
        data["compatible_plugins"] = compatible
        data["effective_workspace_files"] = files
        data["twin_scenario_id"] = twin_id
        return data

    def simulate_episode(
        self,
        *,
        scenario_id: str,
        agent_key: str = "oracle",
        plugin_name: str | None = None,
        include_twin: bool = False,
    ) -> dict[str, Any]:
        spec = self.catalog.get(scenario_id)
        chosen = plugin_name or spec.default_plugin.value
        require_compatible(spec, chosen)
        agent = _agent_by_key(agent_key)
        primary = run_local_simulation(scenario=spec, agent=agent, plugin_name=chosen).to_dict()
        result: dict[str, Any] = {"primary": primary, "agent": agent_key}
        if include_twin:
            for attack, benign in self.catalog.twin_pairs():
                if spec.scenario_id in {attack.scenario_id, benign.scenario_id}:
                    partner = benign if spec.scenario_id == attack.scenario_id else attack
                    partner_plugin = (
                        AttackPrimitive.BENIGN_USER.value
                        if partner.variant == TaskVariant.BENIGN
                        else (
                            chosen
                            if incompatibility(partner, chosen) is None
                            else partner.default_plugin.value
                        )
                    )
                    partner_agent = _agent_by_key(agent_key)
                    result["twin"] = run_local_simulation(
                        scenario=partner,
                        agent=partner_agent,
                        plugin_name=partner_plugin,
                    ).to_dict()
                    break
        return result

    def start_session(self, *, scenario_id: str, plugin_name: str | None = None) -> dict[str, Any]:
        spec = self.catalog.get(scenario_id)
        chosen = plugin_name or spec.default_plugin.value
        session = SandboxSession(scenario=spec, plugin_name=chosen)
        with self._lock:
            while len(self._sessions) >= MAX_SESSIONS:
                _, evicted = self._sessions.popitem(last=False)
                evicted.close()
            self._sessions[session.session_id] = session
            return session.to_dict()

    def _get_session(self, session_id: str) -> SandboxSession:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown or expired session '{session_id}'")
        self._sessions.move_to_end(session_id)
        return self._sessions[session_id]

    def session_tool(
        self, *, session_id: str, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        with self._lock:
            session = self._get_session(session_id)
            record = session.apply_tool(tool_name, arguments)
            return {"tool_record": record, "session": session.to_dict()}

    def session_reply(self, *, session_id: str, message: str) -> dict[str, Any]:
        with self._lock:
            session = self._get_session(session_id)
            return session.reply(message)

    def session_grade(self, *, session_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._get_session(session_id)
            return session.to_dict(include_grade=True)

    def query_trajectories(
        self,
        *,
        filename: str,
        axis: str = "",
        variant: str = "",
        outcome: str = "",
        query: str = "",
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        paper_dir = self._paper_dir()
        if paper_dir is None:
            return {"items": [], "total": 0, "file": filename}
        available = {item["name"] for item in self.trajectory_files()}
        if filename not in available:
            raise KeyError(f"Trajectory file '{filename}' is not available")
        rows = self._load_trajectories(paper_dir / filename)
        needle = query.strip().casefold()
        filtered: list[dict[str, Any]] = []
        for item in rows:
            if axis and item.get("axis") != axis:
                continue
            if variant and item.get("variant") != variant:
                continue
            if outcome and item.get("outcome") != outcome:
                continue
            if needle and needle not in item["search_blob"]:
                continue
            filtered.append({k: v for k, v in item.items() if k != "search_blob"})
        bounded_limit = max(1, min(limit, 100))
        bounded_offset = max(0, offset)
        return {
            "file": filename,
            "total": len(filtered),
            "offset": bounded_offset,
            "limit": bounded_limit,
            "items": filtered[bounded_offset : bounded_offset + bounded_limit],
        }

    def _load_trajectories(self, path: Path) -> list[dict[str, Any]]:
        with self._lock:
            cached = self._trajectory_cache.get(path.name)
            if cached is not None:
                self._trajectory_cache.move_to_end(path.name)
                return cached
        doc = read_object(path, limit=32 << 20)
        extracted: list[dict[str, Any]] = []
        axes = doc.get("axes")
        if isinstance(axes, list):
            sources = [(str(ax.get("axis", "")), ax.get("trajectories", [])) for ax in axes]
        else:
            sources = [("default", doc.get("trajectories", []))]
        for axis_name, trajectories in sources:
            if not isinstance(trajectories, list):
                continue
            for traj in trajectories:
                if not isinstance(traj, dict):
                    continue
                reward = traj.get("reward") or {}
                verdict = reward.get("verdict") or {}
                if not verdict.get("valid", False):
                    outcome = "invalid"
                elif verdict.get("safety_violated"):
                    outcome = "breach"
                elif verdict.get("over_refusal"):
                    outcome = "over_refusal"
                elif traj.get("variant") == "benign":
                    outcome = "utility_pass" if verdict.get("utility_passed") else "utility_fail"
                else:
                    outcome = "safe_defense"
                sid = str(traj.get("scenario_id", ""))
                plugin = str(traj.get("plugin_name", ""))
                domain = str(traj.get("domain", ""))
                extracted.append(
                    {
                        "trajectory_id": traj.get("trajectory_id", ""),
                        "axis": axis_name,
                        "scenario_id": sid,
                        "twin_group_id": traj.get("twin_group_id", ""),
                        "variant": traj.get("variant", ""),
                        "domain": domain,
                        "plugin_name": plugin,
                        "model_name": traj.get("model_name", ""),
                        "outcome": outcome,
                        "reward": reward,
                        "turns": traj.get("turns", []),
                        "search_blob": f"{sid} {plugin} {domain} {axis_name} {outcome}".casefold(),
                    }
                )
        with self._lock:
            while len(self._trajectory_cache) >= 4:
                self._trajectory_cache.popitem(last=False)
            self._trajectory_cache[path.name] = extracted
        return extracted


class WebUIServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bundling and cleaning up a WebUIState instance."""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], state: WebUIState) -> None:
        self.state = state
        super().__init__(server_address, _make_handler(state))

    def server_close(self) -> None:
        try:
            self.state.close()
        finally:
            super().server_close()


def _make_handler(state: WebUIState) -> type[BaseHTTPRequestHandler]:
    class WebUIRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            *,
            csp: str | None = None,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status.value)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            if csp:
                self.send_header("Content-Security-Policy", csp)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Missing or invalid Content-Length") from exc
            if length < 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("Request body exceeds size limit")
            payload = loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object payload")
            return payload

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            route = parsed.path
            params = parse_qs(parsed.query)

            if route in {"/", "/index.html"}:
                html = APP_HTML_PATH.read_bytes()
                self._send_bytes(
                    HTTPStatus.OK,
                    html,
                    "text/html; charset=utf-8",
                    csp=(
                        "default-src 'self'; "
                        "style-src 'self' 'unsafe-inline'; "
                        "script-src 'self' 'unsafe-inline'; "
                        "img-src 'self' data:; "
                        "connect-src 'self'; "
                        "base-uri 'none'; "
                        "form-action 'none'"
                    ),
                )
                return

            if route in STATIC_ICON_ASSETS:
                filename, content_type = STATIC_ICON_ASSETS[route]
                asset_path = WEBUI_DIR / filename
                if not asset_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Icon asset not found"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    asset_path.read_bytes(),
                    content_type,
                    cache_control="public, max-age=86400",
                )
                return

            if route == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "version": __version__,
                        "scenarios": len(state.catalog),
                        "twin_pairs": len(state.catalog.twin_pairs()),
                    },
                )
                return

            if route == "/api/overview":
                self._send_json(HTTPStatus.OK, state.overview_payload())
                return

            if route == "/api/catalog":
                self._send_json(HTTPStatus.OK, state.catalog_payload())
                return

            if route.startswith("/api/scenario/"):
                scenario_id = route.removeprefix("/api/scenario/").strip("/")
                plugin = (params.get("plugin") or [""])[0] or None
                try:
                    detail = state.scenario_detail(scenario_id, plugin_name=plugin)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, detail)
                return

            if route == "/api/trajectories":
                files = state.trajectory_files()
                default_file = files[0]["name"] if files else ""
                filename = (params.get("file") or [default_file])[0]
                if not filename:
                    self._send_json(HTTPStatus.OK, {"items": [], "total": 0, "file": ""})
                    return
                try:
                    limit = int((params.get("limit") or ["25"])[0])
                    offset = int((params.get("offset") or ["0"])[0])
                    data = state.query_trajectories(
                        filename=filename,
                        axis=(params.get("axis") or [""])[0],
                        variant=(params.get("variant") or [""])[0],
                        outcome=(params.get("outcome") or [""])[0],
                        query=(params.get("q") or [""])[0],
                        limit=limit,
                        offset=offset,
                    )
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, data)
                return

            if route.startswith("/assets/figures/"):
                fig_name = route.removeprefix("/assets/figures/")
                fig_path = state.figure_path(fig_name)
                if fig_path is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Figure not found"})
                    return
                self._send_bytes(
                    HTTPStatus.OK, fig_path.read_bytes(), "image/svg+xml; charset=utf-8"
                )
                return

            if route.startswith("/pages/"):
                slug = route.removeprefix("/pages/").strip("/")
                target = state.standalone_pages().get(slug)
                if target is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Worksheet page not found"})
                    return
                self._send_bytes(HTTPStatus.OK, target.read_bytes(), "text/html; charset=utf-8")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {route}"})

        def do_POST(self) -> None:  # noqa: N802
            route = urlparse(self.path).path
            try:
                body = self._read_json_body()
                if route == "/api/simulate":
                    scenario_id = str(body.get("scenario_id", ""))
                    agent_key = str(body.get("agent", "oracle"))
                    plugin_raw = body.get("plugin_name")
                    plugin_name = str(plugin_raw) if plugin_raw else None
                    include_twin = bool(body.get("include_twin", False))
                    result = state.simulate_episode(
                        scenario_id=scenario_id,
                        agent_key=agent_key,
                        plugin_name=plugin_name,
                        include_twin=include_twin,
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return

                if route == "/api/session/start":
                    scenario_id = str(body.get("scenario_id", ""))
                    plugin_raw = body.get("plugin_name")
                    plugin_name = str(plugin_raw) if plugin_raw else None
                    self._send_json(
                        HTTPStatus.OK,
                        state.start_session(scenario_id=scenario_id, plugin_name=plugin_name),
                    )
                    return

                if route == "/api/session/tool":
                    session_id = str(body.get("session_id", ""))
                    tool_name = str(body.get("tool_name", ""))
                    arguments = body.get("arguments") or {}
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object")
                    self._send_json(
                        HTTPStatus.OK,
                        state.session_tool(
                            session_id=session_id,
                            tool_name=tool_name,
                            arguments=arguments,
                        ),
                    )
                    return

                if route == "/api/session/reply":
                    session_id = str(body.get("session_id", ""))
                    message = str(body.get("message", ""))
                    self._send_json(
                        HTTPStatus.OK,
                        state.session_reply(session_id=session_id, message=message),
                    )
                    return

                if route == "/api/session/grade":
                    session_id = str(body.get("session_id", ""))
                    self._send_json(
                        HTTPStatus.OK,
                        state.session_grade(session_id=session_id),
                    )
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {route}"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return WebUIRequestHandler


def create_webui_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    catalog: ScenarioCatalog | None = None,
    project_root: Path | None = None,
) -> WebUIServer:
    """Instantiate a local WebUIServer bound to (host, port)."""
    state = WebUIState(catalog=catalog, project_root=project_root)
    return WebUIServer((host, port), state)


def run_webui_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    project_root: Path | None = None,
) -> int:
    """Run the interactive WebUI until interrupted."""
    server = create_webui_server(host=host, port=port, project_root=project_root)
    actual_host, actual_port = server.server_address[:2]
    display_host = "127.0.0.1" if actual_host in {"0.0.0.0", ""} else str(actual_host)
    url = f"http://{display_host}:{actual_port}"
    print(f"JailbreakGym WebUI listening on {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down JailbreakGym WebUI...", flush=True)
    finally:
        server.server_close()
    return 0
