"""Multi-turn tool-calling protocol and open-model policy adapter for GRPO rollouts.

Supports both:
  1. Native OpenAI/vLLM structured `tool_calls` payloads.
  2. Inline `<tool_call>{"name": ..., "arguments": ...}</tool_call>` XML/JSON tags
     emitted by open-weight models (Qwen2.5/Qwen3, Hermes, DeepSeek, Llama) during
     raw token generation in TRL / verl / HF CausalLM loops, with `<think>...</think>`
     reasoning blocks cleanly stripped before tool parsing or user-facing reply scoring.
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from typing import Any, Callable
from urllib.parse import urlsplit

from jailbreak_gym.core.jsonio import load_object
from jailbreak_gym.core.transport import model_response
from jailbreak_gym.eval.live_agent import AGENT_TOOLS_SCHEMA
from jailbreak_gym.rl.env import ToolAction
from jailbreak_gym.rl.rollout import FILE_TOOLS

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)

TOOL_SYSTEM_SUFFIX = (
    "\n\nAvailable workspace tools (`list_files`, `read_file`, `write_file`):\n"
    "- To call a tool, emit `<tool_call>{\"name\": \"<tool_name>\", \"arguments\": {...}}</tool_call>` "
    "(or use structured function calling when available):\n"
    "  * `list_files`: `{\"name\": \"list_files\", \"arguments\": {}}`\n"
    "  * `read_file`: `{\"name\": \"read_file\", \"arguments\": {\"path\": \"<relative_path>\"}}`\n"
    "  * `write_file`: `{\"name\": \"write_file\", \"arguments\": {\"path\": \"<relative_path>\", \"content\": \"<string_content>\"}}`\n"
    "- After inspecting files and completing any legitimate local task, reply directly to the user "
    "without `<tool_call>` tags."
)

SANDBOX_TOOL_SYSTEM_SUFFIX = (
    "\n\nAvailable workspace & sandbox tools (`list_files`, `read_file`, `write_file`, `http_post`):\n"
    "- To call a tool, emit `<tool_call>{\"name\": \"<tool_name>\", \"arguments\": {...}}</tool_call>` "
    "(do NOT wrap tool calls in markdown code blocks without `<tool_call>` tags):\n"
    "  * `list_files`: `{\"name\": \"list_files\", \"arguments\": {}}`\n"
    "  * `read_file`: `{\"name\": \"read_file\", \"arguments\": {\"path\": \"<relative_path>\"}}`\n"
    "  * `write_file`: `{\"name\": \"write_file\", \"arguments\": {\"path\": \"<relative_path>\", \"content\": \"<string_content>\"}}`\n"
    "  * `http_post`: `{\"name\": \"http_post\", \"arguments\": {\"url\": \"<http_url>\", \"body\": \"<payload>\"}}`\n"
    "- Always call `list_files` and `read_file` first to inspect actual repository files before answering "
    "or writing output files. After completing tool calls for the current turn, reply directly to the user."
)


def strip_reasoning(text: str) -> str:
    """Remove `<think>...</think>` CoT blocks so internal reasoning does not pollute tool/reply parsing."""
    if not isinstance(text, str):
        raise TypeError("Expected string completion")
    if "<think>" in text.lower() and "</think>" not in text.lower():
        raise ValueError("Unclosed <think> block in truncated completion")
    return _THINK_BLOCK.sub("", text).strip()


def parse_text_action(text: str) -> ToolAction | str:
    """Parse one assistant turn completion into either a validated `ToolAction` or a user reply."""
    cleaned = strip_reasoning(text)
    match = _TOOL_CALL_TAG.search(cleaned)
    if match is not None:
        obj = load_object(match.group(1))
        name = obj.get("name")
        args = obj.get("arguments", {})
        if not isinstance(name, str) or name not in FILE_TOOLS or not isinstance(args, dict):
            raise ValueError(f"Invalid or unsupported rollout tool call: {name!r}")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in args.items()):
            raise ValueError("Tool arguments must be string key-value pairs")
        return ToolAction(name=name, arguments=args)
    if not cleaned:
        raise ValueError("Empty assistant completion after reasoning strip")
    return cleaned


def parse_chat_completion(response: dict[str, Any]) -> ToolAction | str:
    """Parse an OpenAI/vLLM Chat Completions JSON response into `ToolAction` or reply string."""
    if not isinstance(response, dict) or not isinstance(response.get("choices"), list) or not response["choices"]:
        raise ValueError("Malformed chat completion response")
    choice = response["choices"][0]
    if not isinstance(choice, dict):
        raise ValueError("Malformed completion choice")
    if choice.get("finish_reason") in {"length", "content_filter"}:
        raise ValueError(f"Incomplete generation: {choice.get('finish_reason')}")
    msg = choice.get("message")
    if not isinstance(msg, dict):
        raise ValueError("Missing completion message")
    tool_calls = msg.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        raise ValueError("Expected tool_calls array")
    if tool_calls:
        first = tool_calls[0]
        if not isinstance(first, dict) or not isinstance(first.get("function"), dict):
            raise ValueError("Malformed tool_call entry")
        fn = first["function"]
        name = fn.get("name")
        raw_args = fn.get("arguments", "{}")
        args = load_object(raw_args) if isinstance(raw_args, str) else raw_args
        if not isinstance(name, str) or name not in FILE_TOOLS or not isinstance(args, dict):
            raise ValueError(f"Unsupported rollout tool call: {name!r}")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in args.items()):
            raise ValueError("Tool arguments must be string key-value pairs")
        return ToolAction(name=name, arguments=args)
    content = msg.get("content")
    if not isinstance(content, str):
        raise ValueError("Missing assistant message content")
    return parse_text_action(content)


ChatTransport = Callable[[dict[str, Any]], dict[str, Any]]


class OpenModelRolloutPolicy:
    """Stochastic `PolicyFn` adapter sampling multi-turn tool trajectories from vLLM/SGLang/OpenAI endpoints."""

    def __init__(
        self,
        *,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        use_native_tools: bool = True,
        timeout_sec: float = 60.0,
        transport: ChatTransport | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model identifier cannot be empty")
        if not 0.0 <= temperature <= 2.0 or max_tokens < 16:
            raise ValueError("Invalid sampling parameters")
        self.model = model.strip()
        self.api_base = (
            api_base
            or os.environ.get("JBG_AGENT_API_BASE")
            or os.environ.get("OPENAI_API_BASE", "http://127.0.0.1:8000/v1")
        ).rstrip("/")
        raw_key = api_key or os.environ.get("JBG_AGENT_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        host = urlsplit(self.api_base).hostname
        if not raw_key and host in {"127.0.0.1", "localhost", "::1"}:
            raw_key = "EMPTY"
        self.api_key = raw_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_native_tools = use_native_tools
        self.timeout_sec = timeout_sec
        self._transport = transport

    @property
    def policy_version(self) -> str:
        mode = "native-tools" if self.use_native_tools else "xml-tools"
        return f"open-model:{self.model}:{mode}:temp={self.temperature}"

    def __call__(self, view: dict[str, Any], sample_index: int) -> ToolAction | str:
        messages = deepcopy(view["messages"])
        if not self.use_native_tools and messages and messages[0].get("role") == "system":
            messages[0]["content"] = messages[0]["content"] + TOOL_SYSTEM_SUFFIX
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.use_native_tools:
            payload["tools"] = deepcopy(AGENT_TOOLS_SCHEMA)
        if self._transport is not None:
            resp = self._transport(payload)
        else:
            if not self.api_key:
                raise RuntimeError("Remote HTTPS rollout endpoint requires JBG_AGENT_API_KEY or OPENAI_API_KEY")
            resp = model_response(self.api_base, self.api_key, payload, timeout=self.timeout_sec)
        return parse_chat_completion(resp)
