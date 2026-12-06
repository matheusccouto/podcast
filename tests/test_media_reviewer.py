"""Offline unit tests for the stateless multimodal media catastrophic-defect gate."""

import base64
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_openrouter.chat_models import _format_message_content
from pydantic import SecretStr

import podcast.__main__ as cli_module
from podcast.agents.reviewer.media import (
    DEFAULT_REVIEWER_MODEL,
    MediaReview,
    OpenRouterMediaReviewer,
)
from podcast.cover import format_cover_prompt
from podcast.models import Episode, Script, Segment, SpeechTurn, SynthesizedAudio
from podcast.settings import Settings


class _FakeStructuredRunnable:
    """Minimal async structured runnable recording HumanMessage inputs."""

    def __init__(self, responses: list[MediaReview]) -> None:
        self._responses = list(responses)
        self.invocations: list[list[HumanMessage]] = []

    async def ainvoke(self, messages: list[HumanMessage]) -> MediaReview:
        """Record incoming messages and return the next canned MediaReview."""
        self.invocations.append(messages)
        return self._responses.pop(0)


class _FakeChatModel:
    """Minimal chat model stub implementing with_structured_output."""

    def __init__(self, responses: list[MediaReview]) -> None:
        self.schema: object | None = None
        self.runnable = _FakeStructuredRunnable(responses)

    def with_structured_output(self, schema: object) -> _FakeStructuredRunnable:
        """Record requested structured schema and return the stub runnable."""
        self.schema = schema
        return self.runnable


@pytest.fixture
def sample_script(sample_turns: list[SpeechTurn]) -> Script:
    """Provide a minimal valid Script for media gate tests."""
    return Script(
        published_at=date(2026, 11, 20),
        title="Ring Buffers no Kernel",
        summary="Como io_uring e ring buffers sem copia cortam latencia de cauda.",
        language="pt-BR",
        segments=[
            Segment(
                story_id="9002",
                title="Zero-Copy Ring Buffers in Rust Async Kernels",
                url="https://example.com/rust-ringbuf",
                key_facts=["Latencia de cauda caiu 42% em proxies de alta carga."],
            ),
        ],
        turns=sample_turns,
    )


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Provide deterministic offline Settings with no .env file."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        openrouter_api_key=SecretStr("test-openrouter-key"),
        exa_api_key=SecretStr("test-exa-key"),
        podcast_owner_email="owner@example.com",
        podcast_dist_dir=tmp_path / "dist",
        podcast_intro_path=None,
        podcast_outro_path=None,
    )


def test_settings_defaults_reviewer_model(test_settings: Settings) -> None:
    """Settings defaults REVIEWER_MODEL to google/gemini-3.5-flash-lite."""
    assert test_settings.reviewer_model == DEFAULT_REVIEWER_MODEL
    assert test_settings.reviewer_model == "google/gemini-3.5-flash-lite"


async def test_review_cover_sends_stateless_jpeg_human_message() -> None:
    """Cover review encodes JPEG as a stateless HumanMessage image block."""
    fake_model = _FakeChatModel([MediaReview(approved=True)])
    reviewer = OpenRouterMediaReviewer(
        api_key=SecretStr("test-key"),
        chat_model=cast("BaseChatModel", fake_model),
    )
    jpeg_bytes = b"\xff\xd8\xffsample-jpeg-bytes"

    verdict = await reviewer.review_cover(
        jpeg_bytes,
        lead_story="Zero-Copy Ring Buffers in Rust Async Kernels",
    )

    assert verdict == MediaReview(approved=True, defect="")
    assert fake_model.schema is MediaReview
    assert len(fake_model.runnable.invocations) == 1
    messages = fake_model.runnable.invocations[0]
    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    blocks = cast("list[dict[str, Any]]", messages[0].content)
    assert blocks[0]["type"] == "text"
    assert "50x50px" in blocks[0]["text"]
    assert "border" in blocks[0]["text"].lower()
    assert "full-bleed" in blocks[0]["text"].lower()
    assert "Zero-Copy Ring Buffers in Rust Async Kernels" in blocks[0]["text"]
    assert blocks[1] == {
        "type": "image",
        "base64": base64.b64encode(jpeg_bytes).decode("ascii"),
        "mime_type": "image/jpeg",
    }
    wire_blocks = _format_message_content(blocks)
    assert wire_blocks[1] == {
        "type": "image_url",
        "image_url": {
            "url": (
                f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('ascii')}"
            ),
        },
    }


async def test_review_audio_sends_stateless_mp3_human_message() -> None:
    """Audio review encodes MP3 as a stateless HumanMessage input_audio block."""
    fake_model = _FakeChatModel(
        [MediaReview(approved=False, defect="Abruptly truncated mid-sentence")],
    )
    reviewer = OpenRouterMediaReviewer(
        api_key=SecretStr("test-key"),
        chat_model=cast("BaseChatModel", fake_model),
    )
    mp3_bytes = b"ID3sample-mp3-bytes"

    verdict = await reviewer.review_audio(mp3_bytes, language="pt-BR")

    assert verdict == MediaReview(
        approved=False,
        defect="Abruptly truncated mid-sentence",
    )
    assert fake_model.schema is MediaReview
    messages = fake_model.runnable.invocations[0]
    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    blocks = cast("list[dict[str, Any]]", messages[0].content)
    assert blocks[0]["type"] == "text"
    assert "pt-BR" in blocks[0]["text"]
    assert blocks[1] == {
        "type": "audio",
        "base64": base64.b64encode(mp3_bytes).decode("ascii"),
        "mime_type": "audio/mp3",
    }
    wire_blocks = _format_message_content(blocks)
    assert wire_blocks[1] == {
        "type": "input_audio",
        "input_audio": {
            "data": base64.b64encode(mp3_bytes).decode("ascii"),
            "format": "mp3",
        },
    }


async def test_reviewer_rejects_empty_media_without_calling_model() -> None:
    """Empty cover or audio bytes fail locally without invoking OpenRouter."""
    fake_model = _FakeChatModel([])
    reviewer = OpenRouterMediaReviewer(
        api_key=SecretStr("test-key"),
        chat_model=cast("BaseChatModel", fake_model),
    )

    cover_verdict = await reviewer.review_cover(b"")
    audio_verdict = await reviewer.review_audio(b"")

    assert not cover_verdict.approved
    assert "empty" in cover_verdict.defect.lower()
    assert not audio_verdict.approved
    assert "empty" in audio_verdict.defect.lower()
    assert fake_model.runnable.invocations == []


def test_format_cover_prompt_appends_retry_guidance(sample_script: Script) -> None:
    """Retry guidance is appended only when non-empty."""
    base = format_cover_prompt(sample_script)
    with_guidance = format_cover_prompt(
        sample_script,
        retry_guidance="Garbled text across center",
    )

    assert format_cover_prompt(sample_script, retry_guidance=None) == base
    assert with_guidance.startswith(base)
    assert "Garbled text across center" in with_guidance


class _PipelineSpy:
    """Shared fake collaborators and telemetry for run_daily gate tests."""

    def __init__(
        self,
        *,
        script: Script,
        audio_verdicts: list[MediaReview],
        cover_verdicts: list[MediaReview],
    ) -> None:
        self.script = script
        self.audio_verdicts = list(audio_verdicts)
        self.cover_verdicts = list(cover_verdicts)
        self.audio_generates = 0
        self.cover_generates = 0
        self.cover_guidances: list[str | None] = []
        self.audio_reviews: list[tuple[bytes, str]] = []
        self.cover_reviews: list[tuple[bytes, str | None]] = []
        self.published: tuple[SynthesizedAudio, bytes] | None = None
        self.reviewer_model: str | None = None

    async def ainvoke(
        self,
        _state: object,
        *,
        context: object,
        config: object,
    ) -> dict[str, Script]:
        """Return the fixture Script from the stubbed editorial graph."""
        _ = context, config
        return {"script": self.script}

    async def synthesize(
        self,
        turns: list[SpeechTurn],
        *,
        title: str,
    ) -> SynthesizedAudio:
        """Record an audio synthesis attempt and return a tagged MP3 stub."""
        _ = turns, title
        self.audio_generates += 1
        return SynthesizedAudio(
            mp3_bytes=f"ID3-attempt-{self.audio_generates}".encode(),
            duration_seconds=60 + self.audio_generates,
        )

    async def generate_cover(
        self,
        _script: Script,
        *,
        retry_guidance: str | None = None,
    ) -> bytes:
        """Record a cover generation attempt and return tagged JPEG bytes."""
        self.cover_generates += 1
        self.cover_guidances.append(retry_guidance)
        return b"\xff\xd8\xff" + f"cover-attempt-{self.cover_generates}".encode()

    async def review_audio(
        self,
        mp3_bytes: bytes,
        *,
        language: str = "pt-BR",
    ) -> MediaReview:
        """Record an audio review call and return the next canned verdict."""
        self.audio_reviews.append((mp3_bytes, language))
        return self.audio_verdicts.pop(0)

    async def review_cover(
        self,
        jpeg_bytes: bytes,
        *,
        lead_story: str | None = None,
    ) -> MediaReview:
        """Record a cover review call and return the next canned verdict."""
        self.cover_reviews.append((jpeg_bytes, lead_story))
        return self.cover_verdicts.pop(0)

    def recent_episodes(self, _today: date) -> list[Episode]:
        """Return no prior episodes for offline tests."""
        return []

    def publish(
        self,
        published_script: Script,
        audio: SynthesizedAudio,
        *,
        cover_bytes: bytes,
        personas: object,
    ) -> Episode:
        """Record published artifacts and return a stub Episode."""
        _ = personas
        self.published = (audio, cover_bytes)
        return Episode(
            published_at=published_script.published_at,
            title=published_script.title,
            summary=published_script.summary,
            audio_url="https://example.com/episode.mp3",
            byte_length=len(audio.mp3_bytes),
            duration_seconds=audio.duration_seconds,
        )


def _patch_run_daily_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    script: Script,
    audio_verdicts: list[MediaReview],
    cover_verdicts: list[MediaReview],
) -> _PipelineSpy:
    """Stub graph, TTS, cover generator, media reviewer, and feed for run_daily."""
    spy = _PipelineSpy(
        script=script,
        audio_verdicts=audio_verdicts,
        cover_verdicts=cover_verdicts,
    )

    def _make_reviewer(*, api_key: SecretStr, model: str) -> _PipelineSpy:
        _ = api_key
        spy.reviewer_model = model
        return spy

    monkeypatch.setattr(cli_module, "podcast_graph", spy)
    monkeypatch.setattr(cli_module, "OpenRouterTTS", lambda **_kwargs: spy)
    monkeypatch.setattr(
        cli_module,
        "OpenRouterCoverGenerator",
        lambda **_kwargs: type(
            "_CoverAdapter",
            (),
            {"generate": staticmethod(spy.generate_cover)},
        )(),
    )
    monkeypatch.setattr(cli_module, "OpenRouterMediaReviewer", _make_reviewer)
    monkeypatch.setattr(
        cli_module,
        "Feed",
        type("_FeedFactory", (), {"from_settings": staticmethod(lambda _s: spy)}),
    )
    return spy


async def test_run_daily_passes_cover_and_audio_on_first_try(
    monkeypatch: pytest.MonkeyPatch,
    sample_script: Script,
    test_settings: Settings,
) -> None:
    """Approved Cover and Audio publish after exactly 1 generate and 1 review each."""
    spy = _patch_run_daily_pipeline(
        monkeypatch,
        script=sample_script,
        audio_verdicts=[MediaReview(approved=True)],
        cover_verdicts=[MediaReview(approved=True)],
    )

    episode = await cli_module.run_daily(
        settings=test_settings,
        today=sample_script.published_at,
    )

    assert episode.title == sample_script.title
    assert spy.reviewer_model == DEFAULT_REVIEWER_MODEL
    assert spy.audio_generates == 1
    assert spy.cover_generates == 1
    assert len(spy.audio_reviews) == 1
    assert spy.cover_reviews == [
        (
            b"\xff\xd8\xffcover-attempt-1",
            f"{sample_script.segments[0].title} — {sample_script.title}",
        ),
    ]
    assert spy.cover_guidances == [None]
    assert spy.published is not None
    published_audio, published_cover = spy.published
    assert published_audio.mp3_bytes == b"ID3-attempt-1"
    assert published_cover == b"\xff\xd8\xffcover-attempt-1"


async def test_run_daily_retries_cover_once_with_guidance_and_publishes(
    monkeypatch: pytest.MonkeyPatch,
    sample_script: Script,
    test_settings: Settings,
) -> None:
    """Catastrophic Cover rejection retries once with defect guidance and publishes."""
    spy = _patch_run_daily_pipeline(
        monkeypatch,
        script=sample_script,
        audio_verdicts=[MediaReview(approved=True)],
        cover_verdicts=[
            MediaReview(approved=False, defect="Garbled letters across center"),
            MediaReview(approved=True),
        ],
    )

    await cli_module.run_daily(
        settings=test_settings,
        today=sample_script.published_at,
    )

    assert spy.cover_generates == 2
    assert len(spy.cover_reviews) == 2
    assert spy.cover_guidances == [None, "Garbled letters across center"]
    assert spy.audio_generates == 1
    assert len(spy.audio_reviews) == 1
    assert spy.published is not None
    published_audio, published_cover = spy.published
    assert published_audio.mp3_bytes == b"ID3-attempt-1"
    assert published_cover == b"\xff\xd8\xffcover-attempt-2"


async def test_run_daily_retries_audio_once_and_publishes(
    monkeypatch: pytest.MonkeyPatch,
    sample_script: Script,
    test_settings: Settings,
) -> None:
    """Catastrophic Audio rejection re-synthesizes once and publishes."""
    spy = _patch_run_daily_pipeline(
        monkeypatch,
        script=sample_script,
        audio_verdicts=[
            MediaReview(approved=False, defect="12 seconds of dead silence"),
            MediaReview(approved=True),
        ],
        cover_verdicts=[MediaReview(approved=True)],
    )

    await cli_module.run_daily(
        settings=test_settings,
        today=sample_script.published_at,
    )

    assert spy.audio_generates == 2
    assert len(spy.audio_reviews) == 2
    assert spy.cover_generates == 1
    assert len(spy.cover_reviews) == 1
    assert spy.published is not None
    published_audio, published_cover = spy.published
    assert published_audio.mp3_bytes == b"ID3-attempt-2"
    assert published_cover == b"\xff\xd8\xffcover-attempt-1"


async def test_run_daily_fails_loudly_when_cover_retry_still_fails(
    monkeypatch: pytest.MonkeyPatch,
    sample_script: Script,
    test_settings: Settings,
) -> None:
    """Persistent Cover catastrophic defect raises RuntimeError and blocks publish."""
    spy = _patch_run_daily_pipeline(
        monkeypatch,
        script=sample_script,
        audio_verdicts=[MediaReview(approved=True)],
        cover_verdicts=[
            MediaReview(approved=False, defect="Blank black frame"),
            MediaReview(approved=False, defect="Corrupted blocks"),
        ],
    )

    with pytest.raises(RuntimeError, match=r"Cover.*2 attempts.*Corrupted blocks"):
        await cli_module.run_daily(
            settings=test_settings,
            today=sample_script.published_at,
        )

    assert spy.cover_generates == 2
    assert len(spy.cover_reviews) == 2
    assert spy.published is None


async def test_run_daily_fails_loudly_when_audio_retry_still_fails(
    monkeypatch: pytest.MonkeyPatch,
    sample_script: Script,
    test_settings: Settings,
) -> None:
    """Persistent Audio catastrophic defect raises RuntimeError and blocks publish."""
    spy = _patch_run_daily_pipeline(
        monkeypatch,
        script=sample_script,
        audio_verdicts=[
            MediaReview(approved=False, defect="Spoken in English instead of pt-BR"),
            MediaReview(approved=False, defect="Garbled metallic noise"),
        ],
        cover_verdicts=[MediaReview(approved=True)],
    )

    with pytest.raises(
        RuntimeError,
        match=r"Audio.*2 attempts.*Garbled metallic noise",
    ):
        await cli_module.run_daily(
            settings=test_settings,
            today=sample_script.published_at,
        )

    assert spy.audio_generates == 2
    assert len(spy.audio_reviews) == 2
    assert spy.published is None
