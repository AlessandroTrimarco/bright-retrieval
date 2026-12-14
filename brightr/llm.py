"""Structured JSON from Claude, with every call logged.

BRIGHT_BACKEND=claude-code (default)  headless `claude -p` with no tools, no MCP servers, no user settings,
                                      run from an empty temporary directory. All reported numbers use this.
BRIGHT_BACKEND=api                     Anthropic Python SDK (ANTHROPIC_API_KEY). Same prompts and schemas.

Every attempt appends one line to logs/llm_calls.jsonl (stage, model, seconds, tokens, list-price cost
reported by Claude Code, ok/error). BRIGHT_MAX_CALLS (default 2000) is a hard budget across all runs on the
calls that reached the model. An attempt that Claude Code rejects before any model time (duration_api_ms 0,
for example a subscription usage limit) is logged with "reached_model": false, does not count against the
budget, and stops the run (ServiceRejected) instead of burning through the queue; rerun later to resume.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time

from .data import ROOT

BACKEND = os.environ.get("BRIGHT_BACKEND", "claude-code")
MAX_CALLS = int(os.environ.get("BRIGHT_MAX_CALLS", "2000"))
LOG = ROOT / "logs" / "llm_calls.jsonl"
_lock = threading.Lock()


class LLMError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class ServiceRejected(RuntimeError):
    """Claude Code refused the call before any model time; retrying now would only fail again."""


def reached_model(entry: dict) -> bool:
    if "reached_model" in entry:
        return bool(entry["reached_model"])
    return bool(entry.get("ok")) or '"duration_api_ms":0,' not in entry.get("error", "")


def calls_so_far() -> int:
    """Calls that reached the model (successful or not). Rejected attempts are not counted."""
    if not LOG.exists():
        return 0
    with open(LOG, encoding="utf8") as f:
        return sum(1 for line in f if line.strip() and reached_model(json.loads(line)))


def _log(entry: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(LOG, "a", encoding="utf8") as f:
        f.write(json.dumps(entry) + "\n")


def complete_json(prompt: str, schema: dict, system: str, model: str, stage: str, effort: str = "low",
                  timeout: int = 300, retries: int = 1) -> dict:
    schema = _strict(schema)
    last = None
    for attempt in range(retries + 1):
        with _lock:
            if calls_so_far() >= MAX_CALLS:
                raise BudgetExceeded(f"LLM call budget of {MAX_CALLS} reached")
        t = time.time()
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "model": model,
                 "backend": BACKEND, "attempt": attempt, "prompt_chars": len(prompt)}
        try:
            if BACKEND == "claude-code":
                out, usage = _claude_code(prompt, schema, system, model, effort, timeout)
            else:
                out, usage = _api(prompt, schema, system, model, effort, timeout)
            entry.update(ok=True, seconds=round(time.time() - t, 2), **usage)
            _log(entry)
            return out
        except ServiceRejected as e:
            entry.update(ok=False, reached_model=False, seconds=round(time.time() - t, 2), error=str(e)[:300])
            _log(entry)
            raise
        except Exception as e:  # logged and retried; the caller sees the last error
            last = e
            entry.update(ok=False, seconds=round(time.time() - t, 2), error=str(e)[:300])
            _log(entry)
    raise LLMError(str(last))


def _claude_code(prompt, schema, system, model, effort, timeout):
    args = ["claude", "-p", "--setting-sources", "", "--tools", "", "--strict-mcp-config",
            "--model", model, "--effort", effort, "--output-format", "json",
            "--json-schema", json.dumps(schema), "--system-prompt", system]
    with tempfile.TemporaryDirectory() as tmp:  # empty working directory: nothing of the caller's leaks in
        r = subprocess.run(args, input=prompt, capture_output=True, text=True, encoding="utf8", cwd=tmp,
                           timeout=timeout)
    if r.returncode != 0:
        try:
            info = json.loads(r.stdout)
        except ValueError:
            info = {}
        if info.get("duration_api_ms") == 0:
            raise ServiceRejected(f"claude exited with {r.returncode} before any model time: "
                                  f"{str(info.get('result') or info.get('api_error_status'))[:200]}")
        raise LLMError(f"claude exited with {r.returncode}: {(r.stderr or r.stdout)[:300]}")
    out = json.loads(r.stdout)
    if out.get("is_error") or out.get("structured_output") is None:
        raise LLMError(f"claude returned no structured output: {str(out.get('result'))[:300]}")
    u = out.get("usage", {})
    usage = {"input_tokens": u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
             + u.get("cache_read_input_tokens", 0),
             "output_tokens": u.get("output_tokens", 0), "cost_usd": out.get("total_cost_usd")}
    return out["structured_output"], usage


def _api(prompt, schema, system, model, effort, timeout):
    import anthropic

    client = anthropic.Anthropic(timeout=timeout)
    r = client.messages.create(model=model, max_tokens=8000, system=system,
                               messages=[{"role": "user", "content": prompt}],
                               output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    if r.stop_reason in ("refusal", "max_tokens"):
        raise LLMError(f"{model} stopped with {r.stop_reason}")
    text = next((b.text for b in r.content if b.type == "text"), None)
    if text is None:
        raise LLMError(f"{model} returned no text block")
    return json.loads(text), {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
                              "cost_usd": None}


def _strict(schema):
    """Structured outputs want additionalProperties: false on every object."""
    if isinstance(schema, list):
        return [_strict(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: _strict(v) for k, v in schema.items()}
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out
