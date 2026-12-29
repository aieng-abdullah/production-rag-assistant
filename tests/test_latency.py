"""Tests for per-LLM-call latency capture (eval reporting, no gate)."""

import time
from uuid import uuid4

from src.generation.latency import (
    LatencyCallbackHandler,
    disable,
    enable,
    is_enabled,
    percentile,
    record_ms,
    reset,
    snapshot,
    timed,
)


class TestPercentile:
    def test_empty_returns_none(self):
        assert percentile([], 50) is None
        assert percentile([], 95) is None

    def test_single_value(self):
        assert percentile([10.0], 50) == 10.0
        assert percentile([10.0], 95) == 10.0

    def test_nearest_rank(self):
        values = [float(i) for i in range(1, 101)]  # 1..100
        assert percentile(values, 50) == 50.0
        assert percentile(values, 95) == 95.0
        assert percentile(values, 100) == 100.0

    def test_unsorted_input(self):
        assert percentile([3.0, 1.0, 2.0], 50) == 2.0


class TestRecording:
    def setup_method(self):
        reset()
        disable()

    def teardown_method(self):
        reset()
        disable()

    def test_disabled_by_default_ignores_records(self):
        assert not is_enabled()
        record_ms(123.0)
        assert snapshot() == {"p50_ms": None, "p95_ms": None, "n": 0}

    def test_enable_then_record(self):
        enable()
        record_ms(10.0)
        record_ms(20.0)
        record_ms(30.0)
        snap = snapshot()
        assert snap["n"] == 3
        assert snap["p50_ms"] == 20.0
        assert snap["p95_ms"] == 30.0

    def test_enable_clears_previous_samples(self):
        enable()
        record_ms(999.0)
        enable()  # re-enable resets
        assert snapshot()["n"] == 0

    def test_timed_records_when_enabled(self):
        enable()
        with timed():
            time.sleep(0.01)
        snap = snapshot()
        assert snap["n"] == 1
        assert snap["p50_ms"] >= 10.0

    def test_timed_ignores_when_disabled(self):
        with timed():
            pass
        assert snapshot()["n"] == 0

    def test_timed_records_even_on_exception(self):
        enable()
        try:
            with timed():
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert snapshot()["n"] == 1


class TestLatencyCallbackHandler:
    def setup_method(self):
        reset()
        enable()

    def teardown_method(self):
        reset()
        disable()

    def test_llm_start_end_records_duration(self):
        handler = LatencyCallbackHandler()
        run_id = uuid4()
        handler.on_llm_start({}, ["prompt"], run_id=run_id)
        time.sleep(0.005)
        handler.on_llm_end(None, run_id=run_id)
        snap = snapshot()
        assert snap["n"] == 1
        assert snap["p50_ms"] >= 5.0

    def test_chat_model_start_end_records(self):
        handler = LatencyCallbackHandler()
        run_id = uuid4()
        handler.on_chat_model_start({}, [], run_id=run_id)
        handler.on_llm_end(None, run_id=run_id)
        assert snapshot()["n"] == 1

    def test_error_drops_start_without_recording(self):
        handler = LatencyCallbackHandler()
        run_id = uuid4()
        handler.on_llm_start({}, ["prompt"], run_id=run_id)
        handler.on_llm_error(RuntimeError("x"), run_id=run_id)
        assert snapshot()["n"] == 0
        assert run_id not in handler._starts

    def test_end_without_start_is_noop(self):
        handler = LatencyCallbackHandler()
        handler.on_llm_end(None, run_id=uuid4())
        assert snapshot()["n"] == 0
