"""Tests for Config.validate()."""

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
