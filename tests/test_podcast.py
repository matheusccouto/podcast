"""Tests for Pydantic validations, NDCG@k metric, and podcast_graph."""

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from deepeval.dataset import Golden
from deepeval.test_case import LLMTestCase
from langgraph.runtime import Runtime
from pydantic import SecretStr

import podcast.agents.workflow as workflow_module
from evals.conftest import NDCGAtKMetric, load_curator_dataset
from podcast.agents import (
    MAX_SCRIPT_REVISIONS,
    Curator,
    EditorContext,
    PodcastContext,
    PodcastState,
    ScriptReviewContext,
    format_editor_prompt,
    format_review_prompt,
    format_writer_prompt,
    llm_config,
    podcast_graph,
)
from podcast.agents.editor.agent import _SYSTEM_TEMPLATE as _EDITOR_SYSTEM_TEMPLATE
from podcast.agents.editor.agent import _validate_voices as _validate_editor_voices
from podcast.agents.reviewer.script import _SYSTEM_TEMPLATE as _REVIEWER_SYSTEM_TEMPLATE
from podcast.agents.writer.agent import _SYSTEM_TEMPLATE as _WRITER_SYSTEM_TEMPLATE
from podcast.feed import Feed
from podcast.fetcher import ContentFetcher
from podcast.models import (
    CuratedStory,
    Dialogue,
    Episode,
    Persona,
    Script,
    ScriptReview,
    Segment,
    SpeechTurn,
    Story,
    SynthesizedAudio,
)
from podcast.personas import load_persona_soul
from podcast.settings import Settings
from podcast.sources import Source


class InMemorySource:
    """In-memory Source returning controlled test Stories and comments."""

    def __init__(
        self,
        stories: list[Story],
        comments: dict[str, list[str]],
    ) -> None:
        """Store static test Stories and comment lists."""
        self._stories = stories
        self._comments = comments

    async def fetch_stories(self, day: date, limit: int = 30) -> list[Story]:
        """Return up to `limit` configured test Stories for `day`."""
        del day
        return self._stories[:limit]

    async def fetch_comments(self, story_id: str, limit: int = 15) -> list[str]:
        """Return up to `limit` configured comments for `story_id`."""
        return self._comments.get(story_id, [])[:limit]


class InMemoryFetcher:
    """In-memory ContentFetcher returning controlled readable or unreadable bodies."""

    def __init__(self, contents: dict[str, str | None]) -> None:
        """Store static URL-to-content mappings."""
        self._contents = contents

    async def fetch_content(
        self,
        url: str,
        *,
        title: str | None = None,
    ) -> str | None:
        """Return preconfigured Markdown body or None for `url`."""
        del title
        return self._contents.get(url)


@pytest.fixture
def sample_source() -> Source:
    """Provide an in-memory Source with two readable and one bad Story."""
    stories = [
        Story(
            id="9002",
            source="hackernews",
            title="Zero-Copy Ring Buffers in Rust Async Kernels",
            url="https://example.com/rust-ringbuf",
            discussion_url="https://news.ycombinator.com/item?id=9002",
            score=640,
            comment_count=145,
        ),
        Story(
            id="9003",
            source="hackernews",
            title="Unreadable Paywalled Benchmark Story",
            url="https://example.com/paywall",
            discussion_url="https://news.ycombinator.com/item?id=9003",
            score=410,
            comment_count=90,
        ),
        Story(
            id="9004",
            source="hackernews",
            title="SQLite Introduces Built-In Vector Quantization Index",
            url="https://example.com/sqlite-vec",
            discussion_url="https://news.ycombinator.com/item?id=9004",
            score=520,
            comment_count=112,
        ),
    ]
    comments = {
        "9002": [
            "We measured similar tail-latency drops moving away from epoll.",
            "Caveat: registered buffers require careful kernel ulimit tuning.",
        ],
        "9004": [
            "Great for local desktop tools where running pgvector is overkill.",
        ],
    }
    return InMemorySource(stories, comments)


@pytest.fixture
def sample_fetcher() -> ContentFetcher:
    """Provide an in-memory ContentFetcher matching sample_source URLs."""
    contents: dict[str, str | None] = {
        "https://example.com/rust-ringbuf": (
            "A detailed engineering story explaining how io_uring and lock-free "
            "ring buffers in Rust cut tail latency by 42 percent in high-load "
            "network proxies without unsafe heap allocations per packet. " * 3
        ),
        "https://example.com/paywall": None,
        "https://example.com/sqlite-vec": (
            "SQLite engineers published benchmarks showing quantized int8 vector "
            "indexes inside single-file embedded databases reach 12ms p99 search "
            "on one million embeddings with zero external daemon processes. " * 3
        ),
    }
    return InMemoryFetcher(contents)


@pytest.fixture
def graph_settings(tmp_path: Path, live_settings: Settings) -> Settings:
    """Clone live_settings with isolated tmp_path dist dir and distinct test voices."""
    return live_settings.model_copy(
        update={
            "podcast_dist_dir": tmp_path / "dist",
            "persona_a_voice_id": "voice-a",
            "persona_b_voice_id": "voice-b",
        },
    )


@pytest.mark.parametrize(
    ("predicted", "expected_score"),
    [
        (["a", "b", "c", "d", "e"], 1.0),
        (["b", "c", "d", "e", "x"], 0.4677),
        (["x", "y", "z"], 0.0),
    ],
)
def test_ndcg_at_k_scores_exponential_ranking(
    predicted: list[str],
    expected_score: float,
) -> None:
    """NDCGAtKMetric computes exponential NDCG@5 and penalizes missing #1 lead."""
    metric = NDCGAtKMetric(k=5, threshold=0.5)
    case = LLMTestCase(
        input="2026-11-19",
        actual_output=json.dumps(predicted),
        expected_output=json.dumps(["a", "b", "c", "d", "e"]),
    )
    score = metric.measure(case)
    assert score == pytest.approx(expected_score, abs=1e-3)


async def test_curator_includes_recent_episodes_in_jev_payload(
    sample_source: Source,
    sample_fetcher: ContentFetcher,
) -> None:
    """Curator includes recent_episodes metadata in Jev state when provided."""
    captured: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "answers": {
                    "9002": {"score": 4.0},
                    "9004": {"score": 3.0},
                },
            },
        )

    recent = [
        Episode(
            published_at=date(2026, 11, 14),
            title="Gemini 3 Launch",
            summary="Google released Gemini 3 with native tool use.",
            audio_url="https://example.com/episodes/2026-11-14.mp3",
            duration_seconds=300,
            byte_length=4096,
        ),
        Episode(
            published_at=date(2026, 11, 12),
            title="Rust Async Kernels",
            summary="Overview of io_uring adoption in production proxies.",
            audio_url="https://example.com/episodes/2026-11-12.mp3",
            duration_seconds=280,
            byte_length=3500,
        ),
    ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        curator = Curator(
            api_key=SecretStr("test-openrouter-key"),
            source=sample_source,
            fetcher=sample_fetcher,
            recent_episodes=recent,
            client=client,
        )
        segments, _ = await curator.curate(date(2026, 11, 14))

    assert [seg.story_id for seg in segments] == ["9002", "9004"]
    state = captured["body"]["state"]
    assert "recent_episodes" in state["taste_profile"]
    assert state["recent_episodes"] == [
        {
            "date": "2026-11-14",
            "title": "Gemini 3 Launch",
            "summary": "Google released Gemini 3 with native tool use.",
        },
        {
            "date": "2026-11-12",
            "title": "Rust Async Kernels",
            "summary": "Overview of io_uring adoption in production proxies.",
        },
    ]


async def test_curator_omits_recent_episodes_when_empty(
    sample_source: Source,
    sample_fetcher: ContentFetcher,
) -> None:
    """Curator omits recent_episodes from Jev state when none are provided."""
    captured: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"answers": {"9002": {"score": 4.0}}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        curator = Curator(
            api_key=SecretStr("test-openrouter-key"),
            source=sample_source,
            fetcher=sample_fetcher,
            client=client,
        )
        await curator.curate(date(2026, 11, 14))

    assert "recent_episodes" not in captured["body"]["state"]


def _test_personas() -> tuple[Persona, Persona]:
    """Return two distinct test Personas for offline workflow tests."""
    return (
        Persona(name="Alex", role="Builder", tone="Curious", voice_id="voice-a"),
        Persona(name="Clara", role="Skeptic", tone="Dry wit", voice_id="voice-b"),
    )


def _make_dialogue(
    title: str,
    *,
    voice_a: str = "voice-a",
    voice_b: str = "voice-b",
) -> Dialogue:
    """Build a valid Dialogue meeting the minimum spoken-word and turn budgets."""
    filler = " ".join(["palavra"] * 105)
    return Dialogue(
        title=title,
        summary=f"Resumo editorial de {title}.",
        turns=[
            SpeechTurn(voice=voice_a, text=f"Oi Clara, {filler}", instructions=None),
            SpeechTurn(
                voice=voice_b,
                text=f"Oi Alex, {filler}",
                instructions="Light chuckle at the start",
            ),
            SpeechTurn(voice=voice_a, text=f"Olha so, {filler}", instructions=None),
            SpeechTurn(voice=voice_b, text=f"Fechando hoje, {filler}"),
        ],
    )


def _mock_jev_transport() -> httpx.MockTransport:
    """Return a mock transport answering Jev Curator ranking calls offline."""

    def _handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={"answers": {"9002": {"score": 4.0}, "9004": {"score": 3.0}}},
        )

    return httpx.MockTransport(_handler)


async def test_podcast_graph_approves_on_first_pass(
    monkeypatch: pytest.MonkeyPatch,
    sample_source: Source,
    sample_fetcher: ContentFetcher,
) -> None:
    """Approved initial Dialogue skips edit_script with zero revisions."""
    draft = _make_dialogue("Draft Inicial")
    writer_mock = AsyncMock(return_value={"structured_response": draft})
    reviewer_mock = AsyncMock(
        return_value={"structured_response": ScriptReview(approved=True)},
    )
    editor_mock = AsyncMock()

    monkeypatch.setattr(workflow_module.writer, "ainvoke", writer_mock)
    monkeypatch.setattr(workflow_module.script_reviewer, "ainvoke", reviewer_mock)
    monkeypatch.setattr(workflow_module.script_editor, "ainvoke", editor_mock)

    async with httpx.AsyncClient(transport=_mock_jev_transport()) as client:
        result = await podcast_graph.ainvoke(
            PodcastState(episode_date=date(2026, 11, 15)),
            context=PodcastContext(
                personas=_test_personas(),
                openrouter_api_key=SecretStr("test-key"),
                source=sample_source,
                fetcher=sample_fetcher,
                client=client,
            ),
        )

    assert writer_mock.await_count == 1
    assert reviewer_mock.await_count == 1
    assert editor_mock.await_count == 0
    assert result["script_revisions"] == 0
    assert result["script_review"] == ScriptReview(approved=True)
    assert result["script"].title == "Draft Inicial"
    assert reviewer_mock.await_args is not None
    reviewer_payload = reviewer_mock.await_args.args[0]["messages"][0]["content"]
    assert (
        "Lead Story: Zero-Copy Ring Buffers in Rust Async Kernels" in reviewer_payload
    )


async def test_podcast_graph_reject_then_approve_edits_surgically(
    monkeypatch: pytest.MonkeyPatch,
    sample_source: Source,
    sample_fetcher: ContentFetcher,
) -> None:
    """Single rejection runs one surgical edit with only Dialogue and feedback."""
    draft = _make_dialogue("Draft Com Bio")
    edited = _make_dialogue("Draft Polido")
    feedback = "Turn 0: remove recited bio from opening and hook straight into lead."

    writer_mock = AsyncMock(return_value={"structured_response": draft})
    reviewer_mock = AsyncMock(
        side_effect=[
            {"structured_response": ScriptReview(approved=False, feedback=feedback)},
            {"structured_response": ScriptReview(approved=True)},
        ],
    )
    editor_mock = AsyncMock(return_value={"structured_response": edited})

    monkeypatch.setattr(workflow_module.writer, "ainvoke", writer_mock)
    monkeypatch.setattr(workflow_module.script_reviewer, "ainvoke", reviewer_mock)
    monkeypatch.setattr(workflow_module.script_editor, "ainvoke", editor_mock)

    async with httpx.AsyncClient(transport=_mock_jev_transport()) as client:
        result = await podcast_graph.ainvoke(
            PodcastState(episode_date=date(2026, 11, 15)),
            context=PodcastContext(
                personas=_test_personas(),
                openrouter_api_key=SecretStr("test-key"),
                source=sample_source,
                fetcher=sample_fetcher,
                client=client,
            ),
        )

    assert writer_mock.await_count == 1
    assert editor_mock.await_count == 1
    assert reviewer_mock.await_count == 2
    assert result["script_revisions"] == 1
    assert result["script_review"] == ScriptReview(approved=True)
    assert result["script"].title == "Draft Polido"

    assert editor_mock.await_args is not None
    editor_payload = editor_mock.await_args.args[0]["messages"][0]["content"]
    assert feedback in editor_payload
    assert "Draft Com Bio" in editor_payload
    assert "io_uring" not in editor_payload


async def test_podcast_graph_caps_revisions_and_logs_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sample_source: Source,
    sample_fetcher: ContentFetcher,
) -> None:
    """Repeated rejections cap at MAX_SCRIPT_REVISIONS, warn, and ship latest Script."""
    draft = _make_dialogue("Draft 0")
    edit_1 = _make_dialogue("Draft 1")
    edit_2 = _make_dialogue("Draft 2 Final")

    writer_mock = AsyncMock(return_value={"structured_response": draft})
    reviewer_mock = AsyncMock(
        side_effect=[
            {"structured_response": ScriptReview(approved=False, feedback="Fix 1")},
            {"structured_response": ScriptReview(approved=False, feedback="Fix 2")},
            {"structured_response": ScriptReview(approved=False, feedback="Nit 3")},
        ],
    )
    editor_mock = AsyncMock(
        side_effect=[
            {"structured_response": edit_1},
            {"structured_response": edit_2},
        ],
    )

    monkeypatch.setattr(workflow_module.writer, "ainvoke", writer_mock)
    monkeypatch.setattr(workflow_module.script_reviewer, "ainvoke", reviewer_mock)
    monkeypatch.setattr(workflow_module.script_editor, "ainvoke", editor_mock)

    with caplog.at_level(logging.WARNING, logger="podcast.agents.workflow"):
        async with httpx.AsyncClient(transport=_mock_jev_transport()) as client:
            result = await podcast_graph.ainvoke(
                PodcastState(episode_date=date(2026, 11, 15)),
                context=PodcastContext(
                    personas=_test_personas(),
                    openrouter_api_key=SecretStr("test-key"),
                    source=sample_source,
                    fetcher=sample_fetcher,
                    client=client,
                ),
            )

    assert writer_mock.await_count == 1
    assert editor_mock.await_count == MAX_SCRIPT_REVISIONS
    assert reviewer_mock.await_count == MAX_SCRIPT_REVISIONS + 1
    assert result["script_revisions"] == MAX_SCRIPT_REVISIONS
    assert result["script_review"] == ScriptReview(approved=False, feedback="Nit 3")
    assert result["script"].title == "Draft 2 Final"
    assert any(
        record.levelno == logging.WARNING
        and "proceeding with latest draft" in record.message
        for record in caplog.records
    )


def test_review_and_editor_validate_persona_voices() -> None:
    """Contexts and editor after_agent middleware reject invalid Persona voice_ids."""
    duplicate_personas = (
        Persona(name="Alex", role="Builder", tone="Curious", voice_id="same-voice"),
        Persona(name="Clara", role="Skeptic", tone="Dry wit", voice_id="same-voice"),
    )
    with pytest.raises(ValueError, match="distinct, non-empty voice_id"):
        ScriptReviewContext(personas=duplicate_personas)
    with pytest.raises(ValueError, match="distinct, non-empty voice_id"):
        EditorContext(personas=duplicate_personas)

    personas = _test_personas()
    runtime = Runtime(context=EditorContext(personas=personas))

    valid_dialogue = _make_dialogue("Valid Voices")
    _validate_editor_voices.after_agent(
        {"messages": [], "structured_response": valid_dialogue},
        runtime,
    )

    bad_dialogue = _make_dialogue("Bad Voices", voice_a="unknown-voice")
    with pytest.raises(ValueError, match="Unknown voice"):
        _validate_editor_voices.after_agent(
            {"messages": [], "structured_response": bad_dialogue},
            runtime,
        )


@pytest.mark.parametrize("language", ["en-US", "es-ES"])
def test_writer_reviewer_and_editor_prompts_render_multilingual(
    language: str,
) -> None:
    """Writer, Reviewer, and Editor templates stay general across languages."""
    personas = _test_personas()

    writer_sys = _WRITER_SYSTEM_TEMPLATE.format(
        language=language,
        personas=personas,
    )
    reviewer_sys = _REVIEWER_SYSTEM_TEMPLATE.format(
        language=language,
        personas=personas,
    )
    editor_sys = _EDITOR_SYSTEM_TEMPLATE.format(
        language=language,
        personas=personas,
    )
    for rendered in (writer_sys, reviewer_sys, editor_sys):
        assert language in rendered
        assert "pt-BR" not in rendered
        assert "daily" in rendered.lower()
    assert "14 mil" not in writer_sys
    assert "E-U Login" not in writer_sys
    assert "weekly" not in writer_sys.lower()
    assert "weekly" not in reviewer_sys.lower()


def test_review_and_editor_user_prompts_format_payloads() -> None:
    """Reviewer and Editor user prompts include lead Story and feedback cleanly."""
    dialogue = _make_dialogue("Multilingual Check")

    review_user = format_review_prompt(dialogue)
    assert "Multilingual Check" in review_user
    assert "Lead Story:" not in review_user

    review_with_lead = format_review_prompt(
        dialogue,
        lead_story_title="Flagship AI Release",
    )
    assert review_with_lead.startswith("Lead Story: Flagship AI Release\n\n")
    assert "Multilingual Check" in review_with_lead

    editor_user = format_editor_prompt(dialogue, "Turn 1: tighten phrasing.")
    assert "Turn 1: tighten phrasing." in editor_user
    assert "Multilingual Check" in editor_user


def test_format_writer_prompt_omits_empty_optional_sections() -> None:
    """Writer user prompt omits empty Key Facts and Discussion sections."""
    stories = [
        CuratedStory(
            title="Lead Without Extras",
            url="https://example.com/lead",
            content="Lead article body.",
        ),
        CuratedStory(
            title="Story With Extras",
            url="https://example.com/second",
            content="Second article body.",
            key_facts=["Latency fell 42%."],
            comments=["Measured similar drops in production."],
        ),
    ]
    prompt = format_writer_prompt(date(2026, 12, 5), stories)

    assert "### LEAD STORY: Lead Without Extras" in prompt
    assert "### STORY 2: Story With Extras" in prompt
    assert "None recorded" not in prompt
    assert "Key Facts:\n  - Latency fell 42%." in prompt
    assert "Discussion:\n  - Measured similar drops in production." in prompt
    assert prompt.count("Key Facts:") == 1
    assert prompt.count("Discussion:") == 1


@pytest.mark.live
async def test_podcast_graph_curates_writes_and_publishes(
    graph_settings: Settings,
    sample_source: Source,
    sample_fetcher: ContentFetcher,
) -> None:
    """LangGraph workflow curates readable Stories, writes turns, and publishes."""
    result = await podcast_graph.ainvoke(
        PodcastState(episode_date=date(2026, 11, 15)),
        context=PodcastContext(
            personas=graph_settings.personas,
            openrouter_api_key=graph_settings.openrouter_api_key,
            curator_model=graph_settings.curator_model,
            language=graph_settings.podcast_language,
            source=sample_source,
            fetcher=sample_fetcher,
        ),
        config=llm_config(
            model=graph_settings.llm_model,
            api_key=graph_settings.openrouter_api_key,
        ),
    )
    script: Script = result["script"]

    assert script.published_at == date(2026, 11, 15)
    assert script.language == "pt-BR"
    assert script.segments
    segment_ids = {segment.story_id for segment in script.segments}
    assert "9003" not in segment_ids
    assert segment_ids & {"9002", "9004"}

    valid_voices = {persona.voice_id for persona in graph_settings.personas}
    assert len(script.turns) >= 4
    assert {turn.voice for turn in script.turns} == valid_voices

    episode = Feed.from_settings(graph_settings).publish(
        script,
        SynthesizedAudio(mp3_bytes=b"ID3testbytes", duration_seconds=360),
    )
    assert episode.published_at == date(2026, 11, 15)
    assert (graph_settings.podcast_dist_dir / "feed.xml").exists()


def test_load_curator_dataset_validates_goldens() -> None:
    """Curator golden JSONC fixtures parse cleanly with unique ranked story IDs."""
    dataset = load_curator_dataset()

    assert len(dataset.goldens) >= 7
    for golden in dataset.goldens:
        assert isinstance(golden, Golden)
        assert golden.name == golden.input
        ranking: list[str] = json.loads(golden.expected_output or "[]")
        assert len(ranking) >= 5
        assert len(ranking) == len(set(ranking))


def test_persona_souls_load_and_render_in_editorial_prompts() -> None:
    """Default Personas load distinct soul files and render cleanly into prompts."""
    settings = Settings(
        openrouter_api_key=SecretStr("test-key"),
        exa_api_key=SecretStr("test-key"),
        podcast_owner_email="owner@example.com",
    )
    carlos, alice = settings.personas
    assert carlos.soul
    assert alice.soul
    assert carlos.soul != alice.soul

    with pytest.raises(FileNotFoundError):
        load_persona_soul("unknown")

    fallback_personas = _test_personas()
    for template in (
        _WRITER_SYSTEM_TEMPLATE,
        _REVIEWER_SYSTEM_TEMPLATE,
        _EDITOR_SYSTEM_TEMPLATE,
    ):
        rendered = template.format(personas=(carlos, alice), language="en-US")
        assert carlos.soul in rendered
        assert alice.soul in rendered
        assert "\n# " not in rendered
        assert carlos.role not in rendered

        fallback = template.format(personas=fallback_personas, language="en-US")
        assert "Builder (tone: Curious)" in fallback
        assert "Skeptic (tone: Dry wit)" in fallback


def test_episode_and_script_slug_and_kind_seams() -> None:
    """Script and Episode validate slugs, require special slug, stay legacy-safe."""
    legacy_episode = Episode.model_validate_json(
        json.dumps(
            {
                "published_at": "2026-11-15",
                "title": "Legacy",
                "summary": "Legacy summary",
                "audio_url": "https://example.com/2026-11-15.mp3",
                "byte_length": 100,
                "duration_seconds": 300,
            },
        ),
    )
    assert legacy_episode.kind == "daily"
    assert legacy_episode.slug is None
    assert legacy_episode.resolved_slug == "2026-11-15"

    with pytest.raises(ValueError, match="explicit `slug`"):
        Episode(
            published_at=date(2026, 11, 15),
            title="Special Without Slug",
            summary="Missing slug",
            audio_url="https://example.com/special.mp3",
            byte_length=100,
            duration_seconds=1200,
            kind="special",
        )

    with pytest.raises(ValueError, match="pattern"):
        Episode(
            published_at=date(2026, 11, 15),
            title="Bad Slug",
            summary="Bad",
            audio_url="https://example.com/bad.mp3",
            byte_length=100,
            duration_seconds=300,
            slug="../escape",
        )

    turns = _make_dialogue("Special").turns
    with pytest.raises(ValueError, match="explicit `slug`"):
        Script(
            published_at=date(2026, 11, 15),
            title="Special Script",
            summary="Missing slug",
            kind="special",
            segments=[Segment(story_id="1", title="Story")],
            turns=turns,
        )

    with pytest.raises(ValueError, match="pattern"):
        Script(
            published_at=date(2026, 11, 15),
            title="Bad Script Slug",
            summary="Bad",
            kind="special",
            slug="bad--slug-",
            segments=[Segment(story_id="1", title="Story")],
            turns=turns,
        )
