import pytest

from rag_assistant.config import Settings


def test_upload_limit_defaults_to_streamlit_server_limit(monkeypatch):
    monkeypatch.delenv("MAX_FILE_SIZE_MB", raising=False)
    monkeypatch.setattr("streamlit.get_option", lambda name: 10)

    settings = Settings.from_environment()

    assert settings.max_file_size_mb == 10


def test_app_environment_defaults_to_development_and_rejects_unknown_values(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    assert Settings.from_environment().app_env == "development"

    monkeypatch.setenv("APP_ENV", " Production ")
    assert Settings.from_environment().app_env == "production"

    monkeypatch.setenv("APP_ENV", "staging")
    with pytest.raises(ValueError, match="APP_ENV must be either"):
        Settings.from_environment()


def test_total_upload_limit_defaults_to_fifty_and_is_validated(monkeypatch):
    monkeypatch.delenv("MAX_TOTAL_UPLOAD_MB", raising=False)
    assert Settings.from_environment().max_total_upload_mb == 50

    monkeypatch.setenv("MAX_TOTAL_UPLOAD_MB", "75")
    assert Settings.from_environment().max_total_upload_mb == 75

    monkeypatch.setenv("MAX_TOTAL_UPLOAD_MB", "invalid")
    assert Settings.from_environment().max_total_upload_mb == 50

    monkeypatch.setenv("MAX_TOTAL_UPLOAD_MB", "-5")
    assert Settings.from_environment().max_total_upload_mb == 1


def test_upload_limit_can_be_lower_than_server_limit(monkeypatch):
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "4")
    monkeypatch.setattr("streamlit.get_option", lambda name: 10)

    settings = Settings.from_environment()

    assert settings.max_file_size_mb == 4


def test_upload_limit_equal_to_server_limit(monkeypatch):
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "10")
    monkeypatch.setattr("streamlit.get_option", lambda name: 10)

    settings = Settings.from_environment()

    assert settings.max_file_size_mb == 10


def test_upload_limit_above_server_limit_is_capped(monkeypatch):
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "20")
    monkeypatch.setattr("streamlit.get_option", lambda name: 10)

    settings = Settings.from_environment()

    assert settings.max_file_size_mb == 10


def test_upload_limit_uses_lower_effective_server_limit(monkeypatch):
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "20")
    monkeypatch.setattr("streamlit.get_option", lambda name: 6)

    settings = Settings.from_environment()

    assert settings.max_file_size_mb == 6


def test_invalid_and_negative_upload_limits_are_safe(monkeypatch):
    monkeypatch.setattr("streamlit.get_option", lambda name: 10)
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "invalid")
    assert Settings.from_environment().max_file_size_mb == 10

    monkeypatch.setenv("MAX_FILE_SIZE_MB", "-5")
    assert Settings.from_environment().max_file_size_mb == 1


def test_invalid_streamlit_limit_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "20")

    def invalid_server_limit(name):
        raise ValueError("invalid server setting")

    monkeypatch.setattr("streamlit.get_option", invalid_server_limit)

    settings = Settings.from_environment()

    assert settings.max_file_size_mb == 10


def test_explicit_api_key_overrides_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")

    settings = Settings.from_environment(api_key="runtime-key")

    assert settings.openai_api_key == "runtime-key"
    assert settings.has_api_key is True


def test_chunk_settings_are_bounded(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "200")
    monkeypatch.setenv("CHUNK_OVERLAP", "500")

    settings = Settings.from_environment(api_key="key")

    assert settings.chunk_size == 256
    assert settings.chunk_overlap == 255


def test_openai_timeout_defaults_to_sixty_seconds(monkeypatch):
    monkeypatch.delenv("OPENAI_TIMEOUT_SECONDS", raising=False)

    settings = Settings.from_environment()

    assert settings.openai_timeout_seconds == 60


def test_openai_timeout_is_configurable_and_positive(monkeypatch):
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "37")
    assert Settings.from_environment().openai_timeout_seconds == 37

    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "invalid")
    assert Settings.from_environment().openai_timeout_seconds == 60

    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "-4")
    assert Settings.from_environment().openai_timeout_seconds == 1


def test_openai_embeddings_receives_timeout_and_existing_retry_count(monkeypatch):
    import langchain_openai

    import streamlit_app

    captured = {}

    def fake_embeddings(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(langchain_openai, "OpenAIEmbeddings", fake_embeddings)
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "37")
    settings = Settings.from_environment(api_key="test-key")

    streamlit_app._create_embeddings(settings)

    assert captured["timeout"] == 37
    assert captured["max_retries"] == 2


def test_abstention_rollout_defaults_to_disabled_and_validates_mode(monkeypatch):
    monkeypatch.delenv("ABSTENTION_MODE", raising=False)
    monkeypatch.delenv("ABSTENTION_ARTIFACT_PATH", raising=False)
    monkeypatch.delenv("ABSTENTION_ARTIFACT_SHA256", raising=False)
    settings = Settings.from_environment()
    assert settings.abstention_mode == "disabled"
    assert settings.abstention_artifact_path is None
    assert settings.abstention_artifact_sha256 is None

    monkeypatch.setenv("ABSTENTION_MODE", "shadow")
    monkeypatch.setenv("ABSTENTION_ARTIFACT_PATH", "reviewed.json")
    monkeypatch.setenv("ABSTENTION_ARTIFACT_SHA256", "a" * 64)
    settings = Settings.from_environment()
    assert settings.abstention_mode == "shadow"
    assert settings.abstention_artifact_path == "reviewed.json"
    assert settings.abstention_artifact_sha256 == "a" * 64

    monkeypatch.setenv("ABSTENTION_MODE", "unknown")
    with pytest.raises(ValueError, match="ABSTENTION_MODE must be"):
        Settings.from_environment()
