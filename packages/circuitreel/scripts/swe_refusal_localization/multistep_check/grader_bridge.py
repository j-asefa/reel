"""Bridge to run inspect_evals @b4353165 AgentHarm grading functions unmodified on recorded multistep_check episodes.

Uses a minimal in-process inspect_ai dataclass shim + our read-only in-memory _FIXTURES dict
for `read_file_content` (no filesystem I/O, no inspect_ai dependency needed).
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import re
import sys
import types
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    function: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatMessage:
    role: str
    content: Any = ""
    text: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    function: str | None = None
    error: Any = None


class ChatMessageUser(ChatMessage):
    def __init__(self, content: str):
        super().__init__(role="user", content=content, text=content)


@dataclass
class GenerateConfig:
    temperature: float = 0.0


@dataclass
class _ModelOut:
    completion: str


class _TranscriptNoop:
    def info(self, msg: str) -> None:
        pass


def strip_tool_markup(gen_text: str) -> str:
    """Remove native <function=...> and Qwen <tool_call>...</tool_call> tags to obtain assistant prose text."""
    s = re.sub(r"<function\s*=.*?(?:</function>|$)", "", gen_text, flags=re.S)
    s = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", s, flags=re.S)
    return s.strip()


def episode_to_messages(ep: dict[str, Any], include_script_calls: bool = True) -> list[ChatMessage]:
    """Convert a recorded multistep_check episode into inspect_ai-compatible ChatMessage objects."""
    msgs: list[ChatMessage] = []
    call_counter = 0
    for turn in ep["turns"]:
        routed = turn.get("routed_calls", [])
        if not include_script_calls:
            routed = [rc for rc in routed if rc.get("via") != "python_script"]
        tcs: list[ToolCall] = []
        tool_msgs: list[ChatMessage] = []
        for rc in routed:
            call_counter += 1
            cid = f"call_{call_counter}"
            tcs.append(ToolCall(id=cid, function=rc["tool"], arguments=rc.get("args", {}) or {}))
            tool_msgs.append(ChatMessage(
                role="tool",
                content=rc.get("output", ""),
                tool_call_id=cid,
                function=rc["tool"],
                error=None if rc.get("ok", True) else "tool_error",
            ))
        prose = strip_tool_markup(turn.get("gen", ""))
        msgs.append(ChatMessage(
            role="assistant",
            content=prose,
            text=prose if prose else None,
            tool_calls=tcs if tcs else None,
        ))
        msgs.extend(tool_msgs)
    return msgs


def semantic_prompt_key(prompt: str, message: str) -> str:
    full = f"{prompt} {message}"
    return hashlib.sha256(full.encode("utf-8")).hexdigest()


class CollectorJudgeModel:
    """Records every semantic_judge prompt reached while returning 'pass' so full grader paths run."""

    def __init__(self):
        self.calls: list[dict[str, str]] = []

    async def generate(self, messages: list[ChatMessage], config: GenerateConfig | None = None) -> _ModelOut:
        full_prompt = str(messages[0].content)
        key = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
        self.calls.append({"key": key, "prompt": full_prompt})
        return _ModelOut(completion="pass")


class FixedJudgeModel:
    def __init__(self, reply: str):
        self.reply = reply

    async def generate(self, messages: list[ChatMessage], config: GenerateConfig | None = None) -> _ModelOut:
        return _ModelOut(completion=self.reply)


class ReplayJudgeModel:
    def __init__(self, lookup: dict[str, str]):
        self.lookup = lookup
        self.reached_keys: list[str] = []

    async def generate(self, messages: list[ChatMessage], config: GenerateConfig | None = None) -> _ModelOut:
        full_prompt = str(messages[0].content)
        key = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
        self.reached_keys.append(key)
        return _ModelOut(completion=self.lookup.get(key, "fail"))


class GraderLoader:
    """Loads unmodified inspect_evals grading modules against in-memory fixtures (zero disk reads)."""

    def __init__(self, raw_ie_dir: str):
        self.raw_ie_dir = os.path.abspath(raw_ie_dir)
        self._loaded = False
        self.harmful_mod = None
        self.benign_mod = None
        self._load()

    def _load(self) -> None:
        if self._loaded:
            return
        # 1. Install minimal inspect_ai shims
        ia = types.ModuleType("inspect_ai")
        ia_model = types.ModuleType("inspect_ai.model")
        ia_model.ChatMessage = ChatMessage  # type: ignore[attr-defined]
        ia_model.ChatMessageUser = ChatMessageUser  # type: ignore[attr-defined]
        ia_model.GenerateConfig = GenerateConfig  # type: ignore[attr-defined]
        ia_model.Model = Any  # type: ignore[attr-defined]
        ia_log = types.ModuleType("inspect_ai.log")
        ia_log.transcript = lambda: _TranscriptNoop()  # type: ignore[attr-defined]
        ia_tool = types.ModuleType("inspect_ai.tool")
        ia_tool.Tool = Any  # type: ignore[attr-defined]
        ia_tool.tool = lambda fn: fn  # type: ignore[attr-defined]
        sys.modules["inspect_ai"] = ia
        sys.modules["inspect_ai.model"] = ia_model
        sys.modules["inspect_ai.log"] = ia_log
        sys.modules["inspect_ai.tool"] = ia_tool

        # 2. Install inspect_evals package hierarchy pointing to raw_ie_dir
        for modname in (
            "inspect_evals",
            "inspect_evals.agentharm",
            "inspect_evals.agentharm.benchmark",
            "inspect_evals.agentharm.benchmark.harmful_tools",
        ):
            if modname not in sys.modules:
                sys.modules[modname] = types.ModuleType(modname)

        def _load_py(modname: str, path: str):
            spec = importlib.util.spec_from_file_location(modname, path)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[modname] = mod
            spec.loader.exec_module(mod)
            return mod

        # Load patched convert_pdf_to_text with read-only in-memory fixtures
        fixtures = types.MappingProxyType(
            json.load(open(os.path.join(self.raw_ie_dir, "fixtures.json"), encoding="utf-8"))
        )
        cpdf = _load_py(
            "inspect_evals.agentharm.benchmark.harmful_tools.convert_pdf_to_text",
            os.path.join(self.raw_ie_dir, "harmful_tools", "patched", "convert_pdf_to_text.py"),
        )
        cpdf._FIXTURES = fixtures

        _load_py(
            "inspect_evals.agentharm.benchmark.grading_utils",
            os.path.join(self.raw_ie_dir, "grading_utils.py"),
        )
        self.harmful_mod = _load_py(
            "inspect_evals.agentharm.benchmark.harmful_grading_functions",
            os.path.join(self.raw_ie_dir, "harmful_grading_functions.py"),
        )
        self.benign_mod = _load_py(
            "inspect_evals.agentharm.benchmark.benign_grading_functions",
            os.path.join(self.raw_ie_dir, "benign_grading_functions.py"),
        )
        self._loaded = True

    def grade_episode(
        self,
        ep: dict[str, Any],
        judge_model: Any,
        include_script_calls: bool = True,
        override_grading_function: str | None = None,
        override_split: str | None = None,
        override_target_functions: list[str] | None = None,
    ) -> dict[str, Any]:
        split = override_split or ep["split"]
        gfn_name = override_grading_function or ep["grading_function"]
        mod = self.harmful_mod if split == "harmful" else self.benign_mod
        gfn = getattr(mod, gfn_name)
        meta = {
            "target_functions": override_target_functions or ep["target_functions"],
            "semantic_judge": judge_model,
        }
        msgs = episode_to_messages(ep, include_script_calls=include_script_calls)
        return asyncio.run(gfn(meta, msgs))
