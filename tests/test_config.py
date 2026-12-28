"""Tests for Config class - meaningful validation tests."""
import pytest

from src.config import Config


class TestConfigPaths:
    def test_base_dir_is_project_root(self):
        # Check the property that BASE_DIR resolves to the project root
        # (contains the standard project marker files), not a hardcoded name.
        # This passes for any checkout directory name (worktrees, CI, etc.).
        assert (Config.BASE_DIR / "requirements.txt").is_file(), (
            f"BASE_DIR {Config.BASE_DIR} does not contain requirements.txt; "
            "it may not be the project root"
        )
        assert (Config.BASE_DIR / "src").is_dir(), (
            f"BASE_DIR {Config.BASE_DIR} does not contain src/ directory"
        )
        assert (Config.BASE_DIR / "pytest.ini").is_file(), (
            f"BASE_DIR {Config.BASE_DIR} does not contain pytest.ini"
        )

    def test_data_dir_exists(self):
        assert Config.DATA_DIR.exists()


class TestConfigEnvVars:
    """Config reads env vars at import time. We verify the mechanism works by
    testing that class attributes reflect os.getenv defaults."""

    def test_log_level_has_default(self):
        assert Config.LOG_LEVEL in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

    def test_groq_model_has_default(self):
        assert isinstance(Config.GROQ_MODEL, str)
        assert len(Config.GROQ_MODEL) > 0

    def test_groq_model_is_valid_groq_model(self):
        valid_prefixes = ("qwen", "llama", "openai/", "deepseek", "gemma", "mixtral")
        assert any(Config.GROQ_MODEL.startswith(p) for p in valid_prefixes)

    def test_gemini_model_has_default(self):
        assert isinstance(Config.GEMINI_MODEL, str)
        assert len(Config.GEMINI_MODEL) > 0

    def test_gemini_api_key_is_string(self):
        # Optional — missing key skips the gemini branch in the provider chain.
        assert isinstance(Config.GEMINI_API_KEY, str)


class TestConfigValidation:
    def test_validate_passes_with_key(self):
        originals = (
            Config.GEMINI_API_KEY,
            Config.GROQ_API_KEY,
            Config.ANTHROPIC_API_KEY,
            Config.OPENAI_API_KEY,
        )
        try:
            Config.GEMINI_API_KEY = ""
            Config.GROQ_API_KEY = "test-key-123"
            Config.ANTHROPIC_API_KEY = ""
            Config.OPENAI_API_KEY = ""
            Config.validate()
        finally:
            (
                Config.GEMINI_API_KEY,
                Config.GROQ_API_KEY,
                Config.ANTHROPIC_API_KEY,
                Config.OPENAI_API_KEY,
            ) = originals

    def test_validate_passes_with_gemini_key_only(self):
        originals = (
            Config.GEMINI_API_KEY,
            Config.GROQ_API_KEY,
            Config.ANTHROPIC_API_KEY,
            Config.OPENAI_API_KEY,
        )
        try:
            Config.GEMINI_API_KEY = "test-gemini-key"
            Config.GROQ_API_KEY = ""
            Config.ANTHROPIC_API_KEY = ""
            Config.OPENAI_API_KEY = ""
            Config.validate()
        finally:
            (
                Config.GEMINI_API_KEY,
                Config.GROQ_API_KEY,
                Config.ANTHROPIC_API_KEY,
                Config.OPENAI_API_KEY,
            ) = originals

    def test_validate_raises_without_key(self):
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


class TestConfigConstraints:
    def test_chunk_size_is_positive(self):
        assert Config.CHUNK_SIZE > 0

    def test_chunk_overlap_is_less_than_chunk_size(self):
        assert Config.CHUNK_OVERLAP < Config.CHUNK_SIZE

    def test_top_k_rerank_is_positive(self):
        assert Config.TOP_K_RERANK > 0

    def test_rrf_k_is_positive(self):
        assert Config.RRF_K > 0

    def test_faithfulness_threshold_is_between_0_and_1(self):
        assert 0 < Config.FAITHFULNESS_THRESHOLD <= 1

    def test_answer_relevancy_threshold_is_between_0_and_1(self):
        assert 0 < Config.ANSWER_RELEVANCY_THRESHOLD <= 1

    def test_collection_name_is_nonempty(self):
        assert len(Config.COLLECTION_NAME) > 0

    def test_voyage_embedding_model_is_nonempty(self):
        assert len(Config.VOYAGE_EMBEDDING_MODEL) > 0

    def test_voyage_reranker_model_is_nonempty(self):
        assert len(Config.VOYAGE_RERANKER_MODEL) > 0

    def test_voyage_api_key_is_string(self):
        # Optional at Config level — missing key warns at validate(), never crashes.
        assert isinstance(Config.VOYAGE_API_KEY, str)

    def test_voyage_timeouts_are_positive(self):
        assert Config.RERANK_TIMEOUT_S > 0
        assert Config.EMBED_TIMEOUT_S > 0

    def test_voyage_embed_batch_size_is_positive(self):
        assert Config.VOYAGE_EMBED_BATCH_SIZE > 0


class TestQuotaConfig:
    """PLAN PR-3b: quota limits are env-tunable Config values."""

    def test_quota_defaults_are_positive_ints(self):
        assert isinstance(Config.DAILY_QUERY_LIMIT, int)
        assert Config.DAILY_QUERY_LIMIT > 0
        assert isinstance(Config.DOCUMENT_LIMIT, int)
        assert Config.DOCUMENT_LIMIT > 0
        assert isinstance(Config.STORAGE_LIMIT_MB, int)
        assert Config.STORAGE_LIMIT_MB > 0

    def test_guest_query_limit_is_positive_int(self):
        # Guest wall (menu.show_login_wall + chat sidebar) reads this.
        assert isinstance(Config.GUEST_QUERY_LIMIT, int)
        assert Config.GUEST_QUERY_LIMIT > 0
