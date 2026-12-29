"""Tests for LLM provider chain, client factory, and retry/failover logic."""

from types import SimpleNamespace

import pytest
from unittest.mock import patch

from src.generation.providers import (
    Provider,
    ProviderOverrides,
    build_provider_chain,
    content_text,
    create_langchain_client,
)


class TestBuildProviderChain:
    """Test that the provider chain is built correctly from Config."""

    @patch("src.config.Config.GROQ_API_KEY", "gsk_test")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.GROQ_MODEL", "llama-3.3-70b-versatile")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "")
    @patch("src.config.Config.OPENAI_API_KEY", "")
    def test_groq_only(self):
        chain = build_provider_chain()
        assert len(chain) == 1
        assert chain[0].name == "groq"
        assert chain[0].api_key == "gsk_test"

    @patch("src.config.Config.GROQ_API_KEY", "gsk_test")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.GROQ_MODEL", "llama-3.3-70b-versatile")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "sk-ant_test")
    @patch("src.config.Config.ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    @patch("src.config.Config.OPENAI_API_KEY", "sk-test")
    @patch("src.config.Config.OPENAI_MODEL", "gpt-4o")
    def test_all_three_providers(self):
        chain = build_provider_chain()
        assert len(chain) == 3
        assert [p.name for p in chain] == ["groq", "anthropic", "openai"]

    @patch("src.config.Config.GROQ_API_KEY", "")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "sk-ant_test")
    @patch("src.config.Config.ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    @patch("src.config.Config.OPENAI_API_KEY", "sk-test")
    @patch("src.config.Config.OPENAI_MODEL", "gpt-4o")
    def test_anthropic_and_openai_only(self):
        chain = build_provider_chain()
        assert len(chain) == 2
        assert [p.name for p in chain] == ["anthropic", "openai"]

    @patch("src.config.Config.GROQ_API_KEY", "")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "")
    @patch("src.config.Config.OPENAI_API_KEY", "")
    def test_no_keys_raises(self):
        with pytest.raises(RuntimeError, match="No LLM providers configured"):
            build_provider_chain()

    @patch("src.config.Config.GROQ_API_KEY", "gsk")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.GROQ_MODEL", "model-groq")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "ant")
    @patch("src.config.Config.ANTHROPIC_MODEL", "model-ant")
    @patch("src.config.Config.OPENAI_API_KEY", "oai")
    @patch("src.config.Config.OPENAI_MODEL", "model-oai")
    def test_preserves_order(self):
        chain = build_provider_chain()
        assert chain[0].name == "groq"
        assert chain[1].name == "anthropic"
        assert chain[2].name == "openai"

    @patch("src.config.Config.GEMINI_API_KEY", "ai_test")
    @patch("src.config.Config.GEMINI_MODEL", "gemini-2.5-flash")
    @patch("src.config.Config.GROQ_API_KEY", "gsk_test")
    @patch("src.config.Config.GROQ_MODEL", "model-groq")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "")
    @patch("src.config.Config.OPENAI_API_KEY", "")
    def test_gemini_first_when_keyed(self):
        chain = build_provider_chain()
        assert [p.name for p in chain] == ["gemini", "groq"]
        assert chain[0].model == "gemini-2.5-flash"

    @patch("src.config.Config.GEMINI_API_KEY", "ai_test")
    @patch("src.config.Config.GEMINI_MODEL", "gemini-2.5-flash")
    @patch("src.config.Config.GROQ_API_KEY", "")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "")
    @patch("src.config.Config.OPENAI_API_KEY", "")
    def test_gemini_only(self):
        chain = build_provider_chain()
        assert len(chain) == 1
        assert chain[0].name == "gemini"
        assert chain[0].api_key == "ai_test"


class TestProviderOverrides:
    """Request-scoped overrides replace global Config mutation (PR-0)."""

    @patch("src.config.Config.GROQ_API_KEY", "gsk_test")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.GROQ_MODEL", "llama-3.1-8b-instant")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "")
    @patch("src.config.Config.ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    @patch("src.config.Config.OPENAI_API_KEY", "")
    @patch("src.config.Config.OPENAI_MODEL", "gpt-4o")
    def test_override_key_adds_provider_without_config_mutation(self):
        overrides = ProviderOverrides(
            anthropic_api_key="sk-ant_ui",
            anthropic_model="claude-3-5-haiku-20241022",
        )
        chain = build_provider_chain(overrides)
        assert [p.name for p in chain] == ["groq", "anthropic"]
        assert chain[1].api_key == "sk-ant_ui"
        assert chain[1].model == "claude-3-5-haiku-20241022"
        # Config untouched
        from src.config import Config
        assert Config.ANTHROPIC_API_KEY == ""

    @patch("src.config.Config.GROQ_API_KEY", "gsk_test")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "sk-ant_env")
    @patch("src.config.Config.ANTHROPIC_MODEL", "claude-env-model")
    @patch("src.config.Config.OPENAI_API_KEY", "")
    @patch("src.config.Config.OPENAI_MODEL", "gpt-4o")
    def test_override_model_wins_over_config_model(self):
        overrides = ProviderOverrides(anthropic_model="claude-ui-model")
        chain = build_provider_chain(overrides)
        anthropic = next(p for p in chain if p.name == "anthropic")
        assert anthropic.api_key == "sk-ant_env"
        assert anthropic.model == "claude-ui-model"

    @patch("src.config.Config.GROQ_API_KEY", "gsk_test")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.GROQ_MODEL", "qwen/qwen3.8-27b")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "")
    @patch("src.config.Config.OPENAI_API_KEY", "")
    def test_groq_model_override_wins_over_config_model(self):
        overrides = ProviderOverrides(groq_model="openai/gpt-oss-20b")

        chain = build_provider_chain(overrides)

        assert chain[0].model == "openai/gpt-oss-20b"

    @patch("src.config.Config.GROQ_API_KEY", "gsk_test")
    @patch("src.config.Config.GEMINI_API_KEY", "")
    @patch("src.config.Config.ANTHROPIC_API_KEY", "")
    @patch("src.config.Config.ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    @patch("src.config.Config.OPENAI_API_KEY", "")
    @patch("src.config.Config.OPENAI_MODEL", "gpt-4o")
    def test_empty_overrides_behave_like_no_overrides(self):
        with_overrides = build_provider_chain(ProviderOverrides())
        without_overrides = build_provider_chain()
        assert with_overrides == without_overrides


class TestCreateLangchainClient:
    """Test that the client factory returns the correct LangChain class."""

    @patch("langchain_groq.ChatGroq")
    def test_groq_client(self, mock_chat_groq):
        provider = Provider("groq", "gsk_test", "llama-3.3-70b-versatile")
        create_langchain_client(provider)
        mock_chat_groq.assert_called_once_with(api_key="gsk_test", model="llama-3.3-70b-versatile")

    @pytest.mark.skipif(
        __import__("importlib").util.find_spec("langchain_google_genai") is None,
        reason="langchain-google-genai not installed",
    )
    @patch("langchain_google_genai.ChatGoogleGenerativeAI")
    def test_gemini_client(self, mock_chat_gemini):
        provider = Provider("gemini", "ai_test", "gemini-2.5-flash")
        create_langchain_client(provider)
        mock_chat_gemini.assert_called_once_with(
            google_api_key="ai_test", model="gemini-2.5-flash"
        )

    @pytest.mark.skipif(
        __import__("importlib").util.find_spec("langchain_anthropic") is None,
        reason="langchain-anthropic not installed",
    )
    @patch("langchain_anthropic.ChatAnthropic")
    def test_anthropic_client(self, mock_chat_anthropic):
        provider = Provider("anthropic", "sk-ant_test", "claude-sonnet-4-20250514")
        create_langchain_client(provider)
        mock_chat_anthropic.assert_called_once_with(api_key="sk-ant_test", model="claude-sonnet-4-20250514")

    @patch("langchain_openai.ChatOpenAI")
    def test_openai_client(self, mock_chat_openai):
        provider = Provider("openai", "sk-test", "gpt-4o")
        create_langchain_client(provider)
        mock_chat_openai.assert_called_once_with(api_key="sk-test", model="gpt-4o")

    def test_unknown_provider_raises(self):
        provider = Provider("unknown", "key", "model")
        with pytest.raises(ValueError, match="Unknown provider"):
            create_langchain_client(provider)


class TestProviderDataclass:
    def test_fields(self):
        p = Provider(name="groq", api_key="key", model="model")
        assert p.name == "groq"
        assert p.api_key == "key"
        assert p.model == "model"


class TestContentText:
    """Gemini returns list-of-blocks content; everyone else returns str."""

    def test_str_content_passthrough(self):
        assert content_text(SimpleNamespace(content='{"a": 1}')) == '{"a": 1}'

    def test_list_of_text_dicts_joined(self):
        resp = SimpleNamespace(
            content=[{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]
        )
        assert content_text(resp) == "hello world"

    def test_list_of_strings_joined(self):
        assert content_text(SimpleNamespace(content=["a", "b"])) == "ab"

    def test_list_of_objects_with_text_attr(self):
        resp = SimpleNamespace(
            content=[SimpleNamespace(text="part1"), SimpleNamespace(text="part2")]
        )
        assert content_text(resp) == "part1part2"

    def test_unknown_block_types_skipped(self):
        resp = SimpleNamespace(content=[{"type": "tool_use"}, "plain", 42])
        assert content_text(resp) == "plain"
