"""Shared pytest fixtures for Podcast unit and integration suites."""

import pytest
from pydantic import ValidationError

from podcast.models import SpeechTurn
from podcast.settings import Settings

_LIVE_API_KEY_FIELDS = {"openrouter_api_key", "exa_api_key"}


@pytest.fixture(scope="session")
def live_settings() -> Settings:
    """Return validated runtime Settings or skip live tests if API keys are unset."""
    try:
        return Settings(podcast_owner_email="owner@example.com")
    except ValidationError as exc:
        errors = exc.errors()
        missing_fields = {
            str(err["loc"][0])
            for err in errors
            if err["type"] == "missing" and err["loc"]
        }
        if (
            len(missing_fields) == len(errors)
            and missing_fields <= _LIVE_API_KEY_FIELDS
        ):
            pytest.skip(
                f"Live API keys not configured: {', '.join(sorted(missing_fields))}",
            )
        raise


@pytest.fixture
def sample_turns() -> list[SpeechTurn]:
    """Return a valid two-turn SpeechTurn sample shared across feed and TTS tests."""
    return [
        SpeechTurn(
            voice="voice-a",
            text="Hoje vamos analisar uma novidade importante de sistemas.",
            instructions="Warm, curious, conversational podcast tone",
        ),
        SpeechTurn(
            voice="voice-b",
            text="Essa mudanca traz ganhos reais de desempenho em producao.",
            instructions="Excited, upbeat reaction",
        ),
    ]
