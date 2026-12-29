"""Tests for Config validation and numeric env var parsing."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


def test_validate_missing_groq_key():
    from src.config import Config
    originals = (
        Config.GEMINI_API_KEY,
        Config.GROQ_API_KEY,
        Config.ANTHROPIC_API_KEY,
        Config.OPENAI_API_KEY,
    )
    try:
        Config.GEMINI_API_KEY = ""
        Config.GROQ_API_KEY = ""
        Config.ANTHROPIC_API_KEY = ""
        Config.OPENAI_API_KEY = ""
        with pytest.raises(EnvironmentError, match="No LLM provider API key found"):
            Config.validate()
    finally:
        (
            Config.GEMINI_API_KEY,
            Config.GROQ_API_KEY,
            Config.ANTHROPIC_API_KEY,
            Config.OPENAI_API_KEY,
        ) = originals


def test_validate_passes_with_key():
    from src.config import Config
    original = Config.GROQ_API_KEY
    Config.GROQ_API_KEY = "test_key_123"
    try:
        Config.validate()
    finally:
        Config.GROQ_API_KEY = original


_CONFIG_PATH = str(Path(__file__).resolve().parent.parent / "src" / "config.py")


def _load_fresh_config(monkeypatch):
    """Execute src/config.py in an isolated namespace without mutating sys.modules."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    namespace = runpy.run_path(_CONFIG_PATH)
    return namespace["Config"]


class TestEnvIntHelper:
    def test_unset_returns_default(self, monkeypatch):
        from src.config import _env_int

        monkeypatch.delenv("TEST_INT_VAR", raising=False)
        assert _env_int("TEST_INT_VAR", 42) == 42

    def test_valid_value_parses(self, monkeypatch):
        from src.config import _env_int

        monkeypatch.setenv("TEST_INT_VAR", "128")
        assert _env_int("TEST_INT_VAR", 64, min_value=1) == 128

    @pytest.mark.parametrize("raw", ["abc", "", "   ", "3.5"])
    def test_malformed_or_empty_names_variable_value_and_type(self, monkeypatch, raw):
        from src.config import _env_int

        monkeypatch.setenv("TEST_INT_VAR", raw)
        with pytest.raises(ValueError) as exc_info:
            _env_int("TEST_INT_VAR", 10)
        msg = str(exc_info.value)
        assert "TEST_INT_VAR" in msg
        assert repr(raw) in msg
        assert "integer" in msg.lower()

    def test_below_min_value_rejected(self, monkeypatch):
        from src.config import _env_int

        monkeypatch.setenv("TEST_INT_VAR", "-5")
        with pytest.raises(ValueError) as exc_info:
            _env_int("TEST_INT_VAR", 10, min_value=0)
        msg = str(exc_info.value)
        assert "TEST_INT_VAR" in msg
        assert "'-5'" in msg

    def test_zero_rejected_when_min_value_is_one(self, monkeypatch):
        from src.config import _env_int

        monkeypatch.setenv("TEST_INT_VAR", "0")
        with pytest.raises(ValueError) as exc_info:
            _env_int("TEST_INT_VAR", 10, min_value=1)
        msg = str(exc_info.value)
        assert "TEST_INT_VAR" in msg
        assert "'0'" in msg


class TestEnvFloatHelper:
    def test_unset_returns_default(self, monkeypatch):
        from src.config import _env_float

        monkeypatch.delenv("TEST_FLOAT_VAR", raising=False)
        assert _env_float("TEST_FLOAT_VAR", 1.5) == 1.5

    def test_valid_value_parses(self, monkeypatch):
        from src.config import _env_float

        monkeypatch.setenv("TEST_FLOAT_VAR", "0.25")
        assert _env_float("TEST_FLOAT_VAR", 0.0, min_value=0.0, max_value=1.0) == 0.25

    @pytest.mark.parametrize("raw", ["abc", "", "   ", "nan", "inf", "-inf"])
    def test_malformed_empty_or_non_finite_names_variable(self, monkeypatch, raw):
        from src.config import _env_float

        monkeypatch.setenv("TEST_FLOAT_VAR", raw)
        with pytest.raises(ValueError) as exc_info:
            _env_float("TEST_FLOAT_VAR", 1.0)
        msg = str(exc_info.value)
        assert "TEST_FLOAT_VAR" in msg
        assert repr(raw) in msg
        assert "float" in msg.lower()

    def test_negative_rejected_when_non_negative(self, monkeypatch):
        from src.config import _env_float

        monkeypatch.setenv("TEST_FLOAT_VAR", "-0.5")
        with pytest.raises(ValueError) as exc_info:
            _env_float("TEST_FLOAT_VAR", 1.0, min_value=0.0)
        msg = str(exc_info.value)
        assert "TEST_FLOAT_VAR" in msg
        assert "'-0.5'" in msg

    def test_zero_rejected_when_strictly_positive(self, monkeypatch):
        from src.config import _env_float

        monkeypatch.setenv("TEST_FLOAT_VAR", "0")
        with pytest.raises(ValueError) as exc_info:
            _env_float("TEST_FLOAT_VAR", 10.0, strictly_positive=True)
        msg = str(exc_info.value)
        assert "TEST_FLOAT_VAR" in msg
        assert "'0'" in msg

    def test_above_max_value_rejected(self, monkeypatch):
        from src.config import _env_float

        monkeypatch.setenv("TEST_FLOAT_VAR", "1.5")
        with pytest.raises(ValueError) as exc_info:
            _env_float("TEST_FLOAT_VAR", 0.0, min_value=0.0, max_value=1.0)
        msg = str(exc_info.value)
        assert "TEST_FLOAT_VAR" in msg
        assert "'1.5'" in msg


class TestConfigNumericEnvVars:
    """Verify every numeric env var on Config fails fast with a named error."""

    _ALL_NUMERIC_VARS = [
        ("VOYAGE_EMBED_BATCH_SIZE", 64, "32", 32),
        ("VOYAGE_EMBED_PACE_S", 21.0, "0", 0.0),
        ("VOYAGE_TPM_LIMIT", 10000, "20000", 20000),
        ("VOYAGE_RPM_LIMIT", 3, "10", 10),
        ("VOYAGE_MAX_WAIT_S", 45.0, "0", 0.0),
        ("VOYAGE_CACHE_TTL_S", 3600, "0", 0),
        ("EMBED_TIMEOUT_S", 30.0, "12.5", 12.5),
        ("RERANK_TIMEOUT_S", 10.0, "5.5", 5.5),
        ("CONTEXT_SECTION_WIDTH", 0, "2", 2),
        ("CONTEXT_NEIGHBOR_WINDOW", 0, "1", 1),
        ("CONTEXT_CHAR_BUDGET", 24000, "0", 0),
        ("DAILY_QUERY_LIMIT", 20, "50", 50),
        ("DOCUMENT_LIMIT", 5, "10", 10),
        ("STORAGE_LIMIT_MB", 100, "250", 250),
        ("GUEST_QUERY_LIMIT", 3, "5", 5),
        ("ANON_QUERY_LIMIT", 3, "4", 4),
        ("ANON_DOCUMENT_LIMIT", 1, "2", 2),
        ("LANGFUSE_SAMPLE_RATE", 0.0, "0.5", 0.5),
        ("JWT_TTL_DAYS", 7, "14", 14),
    ]

    _STRICTLY_POSITIVE_VARS = [
        "VOYAGE_EMBED_BATCH_SIZE",
        "VOYAGE_TPM_LIMIT",
        "VOYAGE_RPM_LIMIT",
        "EMBED_TIMEOUT_S",
        "RERANK_TIMEOUT_S",
        "JWT_TTL_DAYS",
    ]

    def test_defaults_when_unset(self, monkeypatch):
        for name, _, _, _ in self._ALL_NUMERIC_VARS:
            monkeypatch.delenv(name, raising=False)
        cfg = _load_fresh_config(monkeypatch)
        for name, default, _, _ in self._ALL_NUMERIC_VARS:
            value = getattr(cfg, name)
            assert value == default
            assert type(value) is type(default)

    def test_valid_overrides_parse(self, monkeypatch):
        for name, _, raw, _ in self._ALL_NUMERIC_VARS:
            monkeypatch.setenv(name, raw)
        cfg = _load_fresh_config(monkeypatch)
        for name, _, _, expected in self._ALL_NUMERIC_VARS:
            value = getattr(cfg, name)
            assert value == expected
            assert type(value) is type(expected)

    @pytest.mark.parametrize(
        "name", [item[0] for item in _ALL_NUMERIC_VARS]
    )
    @pytest.mark.parametrize("bad_value", ["abc", "", "-1"])
    def test_bad_value_names_env_var(self, monkeypatch, name, bad_value):
        monkeypatch.setenv(name, bad_value)
        with pytest.raises(ValueError, match=name) as exc_info:
            _load_fresh_config(monkeypatch)
        assert repr(bad_value) in str(exc_info.value)

    @pytest.mark.parametrize("name", _STRICTLY_POSITIVE_VARS)
    def test_zero_rejected_for_positive_settings(self, monkeypatch, name):
        monkeypatch.setenv(name, "0")
        with pytest.raises(ValueError, match=name):
            _load_fresh_config(monkeypatch)

    def test_langfuse_sample_rate_above_one_rejected(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "1.5")
        with pytest.raises(ValueError, match="LANGFUSE_SAMPLE_RATE"):
            _load_fresh_config(monkeypatch)

    def test_import_time_failure_in_fresh_process_names_var(self):
        env = os.environ.copy()
        env["VOYAGE_RPM_LIMIT"] = "abc"
        result = subprocess.run(
            [sys.executable, "-c", "import src.config"],
            cwd=str(Path(__file__).resolve().parent.parent),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0
        error_line = result.stderr.strip().splitlines()[-1]
        assert "ValueError:" in error_line
        assert "VOYAGE_RPM_LIMIT" in error_line
        assert "'abc'" in error_line
