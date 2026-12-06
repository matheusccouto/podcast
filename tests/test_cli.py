"""Tests for the CLI entrypoint in podcast.__main__."""

from datetime import date
from pathlib import Path

import pytest
from pydantic_settings import CliApp

import podcast.__main__ as cli_module
from podcast.models import Episode
from podcast.settings import Settings


@pytest.fixture
def cli_run_spy(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Patch run_daily and required env vars to capture CLI invocations."""
    captured: dict[str, object] = {}

    async def _fake_run_daily(
        settings: Settings | None = None,
        *,
        today: date | None = None,
    ) -> Episode:
        """Capture invoked Settings/date and return a minimal Episode."""
        captured["settings"] = settings
        captured["today"] = today
        return Episode(
            published_at=today or date(2026, 12, 6),
            title="Test Episode",
            summary="Summary",
            audio_url="https://example.com/ep.mp3",
            duration_seconds=120,
            byte_length=4096,
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("EXA_API_KEY", "test-exa-key")
    monkeypatch.setenv("PODCAST_OWNER_EMAIL", "owner@example.com")
    monkeypatch.setattr(cli_module, "run_daily", _fake_run_daily)
    return captured


def test_cli_help_lists_options_and_hides_secrets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running `podcast --help` documents CLI options and suppresses secret flags."""
    with pytest.raises(SystemExit) as exc_info:
        CliApp.run(cli_module.PodcastCLI, cli_args=["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "EPISODE-DATE" in output
    assert "--llm-model" in output
    assert "--tts-model" in output
    assert "--cover-model" in output
    assert "--reviewer-model" in output
    assert "--podcast-language" in output
    assert "--podcast-owner-email" in output
    assert "--podcast-dist-dir" in output
    assert "--podcast-intro-path" in output
    assert "--podcast-outro-path" in output
    assert "--openrouter-api-key" not in output
    assert "--exa-api-key" not in output


def test_cli_applies_option_overrides(
    cli_run_spy: dict[str, object],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """CLI flags override Settings fields and pass parsed date into run_daily."""
    dist_dir = tmp_path / "out"

    CliApp.run(
        cli_module.PodcastCLI,
        cli_args=[
            "2026-11-15",
            "--llm-model",
            "custom/llm:free",
            "--tts-model",
            "custom/tts:free",
            "--cover-model",
            "custom/cover:free",
            "--reviewer-model",
            "custom/reviewer:free",
            "--podcast-language",
            "en-US",
            "--podcast-dist-dir",
            str(dist_dir),
        ],
    )

    output = capsys.readouterr().out
    assert "Published 2026-11-15 (120s, 4096 bytes): Test Episode" in output
    invoked_settings = cli_run_spy["settings"]
    assert cli_run_spy["today"] == date(2026, 11, 15)
    assert getattr(invoked_settings, "llm_model", None) == "custom/llm:free"
    assert getattr(invoked_settings, "tts_model", None) == "custom/tts:free"
    assert getattr(invoked_settings, "cover_model", None) == "custom/cover:free"
    assert getattr(invoked_settings, "reviewer_model", None) == "custom/reviewer:free"
    assert getattr(invoked_settings, "podcast_language", None) == "en-US"
    assert getattr(invoked_settings, "podcast_dist_dir", None) == dist_dir


@pytest.mark.parametrize(
    ("raw_arg", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("2026-12-05", date(2026, 12, 5)),
        (" 2026-12-05 ", date(2026, 12, 5)),
        ("2026-12-05T08:15:00Z", date(2026, 12, 5)),
        ("2026-12-05T08:15:00+00:00", date(2026, 12, 5)),
        ("2026-12-05 08:15:00", date(2026, 12, 5)),
        ("2026-12-05T23:30:00-03:00", date(2026, 12, 6)),
        ("2026-12-06T02:30:00Z", date(2026, 12, 6)),
        ("1796524200", date(2026, 12, 6)),
    ],
)
def test_cli_accepts_flexible_date_and_timestamp_positional_args(
    cli_run_spy: dict[str, object],
    raw_arg: str | None,
    expected: date | None,
) -> None:
    """Positional episode_date normalizes blank, date, UTC/offset, and epoch inputs."""
    CliApp.run(
        cli_module.PodcastCLI,
        cli_args=[] if raw_arg is None else [raw_arg],
    )

    assert cli_run_spy["today"] == expected


def test_cli_treats_blank_episode_date_env_var_as_unset(
    cli_run_spy: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty EPISODE_DATE in the environment defaults cleanly to today UTC."""
    monkeypatch.setenv("EPISODE_DATE", "")

    CliApp.run(cli_module.PodcastCLI, cli_args=[])

    assert cli_run_spy["today"] is None
