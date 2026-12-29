"""Per-LLM-call latency capture for eval reporting (p50/p95, score only).

Disabled by default — production paths pay zero cost beyond one bool
check. Eval scripts call `enable()` at start, `snapshot()` at the end,
and write the result into their results JSON. No gate: Gemini free-tier
latency varies too much to threshold on.

Two capture paths:
- `timed()` context manager — wraps direct `client.invoke` calls
  (generation chain, entailment judge).
- `LatencyCallbackHandler` — LangChain callback bound to the Ragas judge
  client, which invokes the model internally.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

__all__ = [
    "LatencyCallbackHandler",
    "disable",
    "enable",
    "is_enabled",
    "percentile",
    "record_ms",
    "reset",
    "snapshot",
    "timed",
]

_lock = Lock()
_enabled = False
_samples_ms: list[float] = []


def enable() -> None:
    """Start recording (clears any samples from a previous run)."""
    global _enabled
    reset()
    with _lock:
        _enabled = True


def disable() -> None:
    global _enabled
    with _lock:
        _enabled = False


def is_enabled() -> bool:
    return _enabled


def reset() -> None:
    with _lock:
        _samples_ms.clear()


def record_ms(ms: float) -> None:
    if not _enabled:
        return
    with _lock:
        _samples_ms.append(ms)


@contextmanager
def timed() -> Iterator[None]:
    """Record wall time of the wrapped block in milliseconds."""
    start = time.perf_counter()
    try:
        yield
    finally:
        record_ms((time.perf_counter() - start) * 1000.0)


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100). None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), -(-p * len(ordered) // 100)))
    return ordered[rank - 1]


def snapshot() -> dict[str, Any]:
    """p50/p95 of recorded LLM-call latencies, in milliseconds."""
    with _lock:
        values = list(_samples_ms)
    return {
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "n": len(values),
    }


class LatencyCallbackHandler(BaseCallbackHandler):
    """LangChain callback: records duration of every LLM/chat-model call.

    For models invoked without an explicit config (Ragas' LangchainLLMWrapper),
    bind the handler at construction or via `with_config(callbacks=[...])`.
    """

    def __init__(self) -> None:
        super().__init__()
        self._starts: dict[UUID, float] = {}

    def _start(self, run_id: UUID) -> None:
        self._starts[run_id] = time.perf_counter()

    def _end(self, run_id: UUID) -> None:
        start = self._starts.pop(run_id, None)
        if start is not None:
            record_ms((time.perf_counter() - start) * 1000.0)

    def on_llm_start(self, serialized: dict, prompts: list[str], *, run_id: UUID, **kwargs: Any) -> None:
        self._start(run_id)

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, **kwargs: Any) -> None:
        self._start(run_id)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._starts.pop(run_id, None)
