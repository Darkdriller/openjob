"""Text-generation backend abstraction.

Backends:

  - ``stub``               Deterministic, no AI. Tests + dry-runs.
  - ``claude_subprocess``  Shells `claude -p <prompt>` per call. No state
                           between calls (cold-start every call, no cache reuse).
  - ``claude_sdk``         Uses ``claude-agent-sdk`` to maintain ONE long-lived
                           Claude Code session per system prompt. Claude's
                           automatic prompt caching kicks in across calls,
                           which makes batch runs ~80% cheaper in input tokens.
                           Sessions auto-reset after N calls to keep the
                           context window from blowing up.
  - ``claude_code``        Back-compat alias for ``claude_subprocess``.
  - ``codex``              Shells out to the OpenAI Codex CLI.

The backend interface is intentionally minimal:

    .complete(system, user, *, want_json=False) -> str

Callers must validate the returned text. ``generate_json`` adds JSON-schema
validation + a single repair retry on parse failure.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft7Validator


class Backend(ABC):
    name: str = "abstract"

    @abstractmethod
    def complete(self, system: str, user: str, *, want_json: bool = False) -> str: ...


@dataclass
class GenJSONResult:
    ok: bool
    data: Any
    raw: str
    error: str = ""


class StubBackend(Backend):
    """Deterministic backend used in tests and dry-runs.

    Returns minimal valid JSON or echoes a transformation of the input. It
    NEVER invents content; for resume tailoring it returns "no changes".
    """

    name = "stub"

    def complete(self, system: str, user: str, *, want_json: bool = False) -> str:
        if want_json:
            # Return a permissive "no-op" object that satisfies any of our
            # schemas: every required key is present, lists are empty.
            obj: dict = {
                "no_op": True,
                "notes": "stub backend: no AI rewrites suggested",
                "bullet_edits": [],
                # Cover-letter shape:
                "subject": "",
                "paragraphs": ["", ""],
                "fact_ids": [""],
                # Job extraction shape:
                "title": "", "company": "", "location_text": "",
                "remote_policy": "unknown",
                "description_text": "", "requirements_text": "",
                # Visa shape:
                "status": "unknown", "reason": "stub backend",
            }
            return json.dumps(obj)
        # For free-form completions (e.g. cover letter), emit a single
        # placeholder paragraph. Claim-checker will allow it because no
        # capitalised company names or fabricated numbers appear.
        return (
            "Thank you for considering my application. "
            "I am interested in this role and look forward to hearing from you."
        )


class _ShellBackend(Backend):
    """Common code for shelling out to a CLI tool."""

    cli: list[str] = []

    def __init__(self, cli: list[str] | None = None, timeout: int = 180) -> None:
        if cli:
            self.cli = cli
        self.timeout = timeout

    def complete(self, system: str, user: str, *, want_json: bool = False) -> str:
        if not self.cli or not shutil.which(self.cli[0]):
            raise RuntimeError(f"backend '{self.name}' requires '{self.cli[:1]}' on PATH")
        prompt = f"<<SYSTEM>>\n{system.strip()}\n<<USER>>\n{user.strip()}"
        if want_json:
            prompt += "\n\nRespond with ONLY the JSON object. No prose, no markdown fences."
        proc = subprocess.run(
            self.cli, input=prompt, capture_output=True, text=True,
            timeout=self.timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{self.name} CLI failed (rc={proc.returncode}): {proc.stderr.strip()[:500]}"
            )
        return proc.stdout.strip()


class ClaudeSubprocessBackend(_ShellBackend):
    """Spawns ``claude -p`` per call. No state, no cache reuse, simple.

    Each call:
      - boots a fresh subprocess (~1-2s of overhead),
      - sends the full system+user prompt as input,
      - reads the response from stdout.

    Use this when you want strict per-call isolation (e.g. determinism for
    tests) or when you can't / don't want to install ``claude-agent-sdk``.
    """

    name = "claude_subprocess"
    cli = ["claude", "-p"]


# Back-compat alias. Older `config.yaml` files use ``backend: "claude_code"``.
ClaudeCodeBackend = ClaudeSubprocessBackend


class ClaudeSDKBackend(Backend):
    """Long-lived Claude Code sessions via ``claude-agent-sdk``.

    Why not just use ``claude_subprocess``?
      - Each subprocess re-sends the same ~5k-token system prompt, paying
        full input tokens every call. With 100 jobs that's ~500k wasted tokens.
      - Subprocess boot (~1-2s) compounds into minutes across a batch.
      - The Agent SDK keeps one session open. Claude's automatic prompt
        caching detects the unchanged system prompt and treats it as a cache
        hit on every subsequent call (input tokens drop ~80%).

    Multiple system prompts: this backend keeps a SEPARATE session per unique
    system prompt (resume tailoring vs cover letter vs job extraction etc.),
    so each system prompt gets its own cached prefix.

    Auto-reset: after ``reset_after_calls`` queries on a single session, we
    close + reopen so the conversation transcript doesn't grow without bound.

    Notes:
      - Async only at the SDK level — we wrap it in a private event loop so
        callers see a synchronous ``.complete()``.
      - Uses Claude Code's subscription auth (same as the ``claude`` CLI).
        No API key required.
    """

    name = "claude_sdk"

    def __init__(self, *, reset_after_calls: int = 20, timeout: int = 240):
        try:
            from claude_agent_sdk import (  # noqa: F401
                ClaudeAgentOptions, ClaudeSDKClient, ResultMessage,
            )
        except ImportError as e:
            raise RuntimeError(
                "Claude Agent SDK not installed. Run:\n"
                "    uv pip install -e \".[ai_sdk]\"\n"
                f"(import error: {e})"
            ) from e
        self._sdk_client_cls = ClaudeSDKClient
        self._sdk_options_cls = ClaudeAgentOptions
        self._sdk_result_msg_cls = ResultMessage
        self._reset_after = max(1, reset_after_calls)
        self._timeout = timeout
        # Private event loop so each .complete() can run async ops safely
        # even when called from non-async code.
        self._loop = asyncio.new_event_loop()
        # session by system-prompt hash: { hash: {"client": ..., "calls": int} }
        self._sessions: dict[str, dict] = {}

    def complete(self, system: str, user: str, *, want_json: bool = False) -> str:
        if want_json:
            user = (
                user.rstrip()
                + "\n\nRespond with ONLY the JSON object. No prose, no markdown fences."
            )
        sys_hash = hashlib.sha256((system or "").encode("utf-8")).hexdigest()[:16]
        sess = self._sessions.get(sys_hash)
        if sess is None or sess["calls"] >= self._reset_after:
            if sess is not None:
                self._loop.run_until_complete(self._aclose(sess["client"]))
            client = self._loop.run_until_complete(self._aopen(system))
            sess = {"client": client, "calls": 0}
            self._sessions[sys_hash] = sess
        text = self._loop.run_until_complete(self._aquery(sess["client"], user))
        sess["calls"] += 1
        return text

    async def _aopen(self, system_prompt: str):
        opts = self._sdk_options_cls(system_prompt=system_prompt)
        client = self._sdk_client_cls(options=opts)
        await client.__aenter__()
        return client

    async def _aclose(self, client) -> None:
        try:
            await client.__aexit__(None, None, None)
        except Exception:
            pass

    async def _aquery(self, client, user_prompt: str) -> str:
        await client.query(user_prompt)
        # Drain messages until ResultMessage.
        async for message in client.receive_response():
            if isinstance(message, self._sdk_result_msg_cls):
                # `result` holds the assistant's final text response.
                return getattr(message, "result", "") or ""
        return ""

    def close(self) -> None:
        for sess in list(self._sessions.values()):
            self._loop.run_until_complete(self._aclose(sess["client"]))
        self._sessions.clear()
        try:
            self._loop.close()
        except Exception:
            pass


class CodexBackend(_ShellBackend):
    """Calls `codex exec` (OpenAI Codex CLI).

    `codex exec` reads a prompt from stdin and emits the assistant's reply on
    stdout. Requires the user to have authenticated.
    """

    name = "codex"
    cli = ["codex", "exec"]


# All accepted backend identifiers (for CLI/config validation).
BACKENDS = ("stub", "claude_subprocess", "claude_code", "claude_sdk", "codex")


def make_backend(spec: str | dict) -> Backend:
    if isinstance(spec, str):
        spec = {"backend": spec}
    name = (spec.get("backend") or "stub").strip()
    if name == "stub":
        return StubBackend()
    if name in ("claude_subprocess", "claude_code"):
        return ClaudeSubprocessBackend()
    if name == "claude_sdk":
        opts: dict = {}
        if "reset_after_calls" in spec:
            opts["reset_after_calls"] = int(spec["reset_after_calls"])
        return ClaudeSDKBackend(**opts)
    if name == "codex":
        return CodexBackend()
    raise ValueError(f"unknown ai.backend: {name!r}; choose from {BACKENDS}")


# ---- JSON-validating helper with a single repair retry. -----------------


def _strip_code_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        # Remove leading fence + optional language tag.
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1:]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def generate_json(
    backend: Backend,
    *,
    system: str,
    user: str,
    schema: dict,
) -> GenJSONResult:
    """Ask backend to produce JSON, validate it, retry once with a repair prompt."""
    raw = backend.complete(system=system, user=user, want_json=True)
    text = _strip_code_fence(raw)
    try:
        data = json.loads(text)
        Draft7Validator(schema).validate(data)
        return GenJSONResult(ok=True, data=data, raw=raw)
    except Exception as e1:
        repair_user = (
            f"{user}\n\nYour previous reply could not be parsed:\n"
            f"```\n{raw[:1000]}\n```\nError: {e1}\n"
            "Reply ONLY with a single JSON object that conforms exactly to the schema in the system prompt."
        )
        raw2 = backend.complete(system=system, user=repair_user, want_json=True)
        text2 = _strip_code_fence(raw2)
        try:
            data = json.loads(text2)
            Draft7Validator(schema).validate(data)
            return GenJSONResult(ok=True, data=data, raw=raw2)
        except Exception as e2:
            return GenJSONResult(ok=False, data=None, raw=raw2, error=str(e2))
