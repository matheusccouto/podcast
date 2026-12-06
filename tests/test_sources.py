"""Tests for HackerNewsSource Story and comment collection."""

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import httpx
import pytest

from podcast.models import Story
from podcast.sources import HackerNewsSource

_SAMPLE_DAY = date(2026, 11, 19)
_HN_TZ = ZoneInfo("America/Los_Angeles")


@pytest.fixture
def live_source() -> HackerNewsSource:
    """Provide a default live HackerNewsSource instance."""
    return HackerNewsSource()


async def test_hackernews_parses_algolia_stories_and_skips_incomplete_hits() -> None:
    """Offline Algolia Search JSON parses into Stories and skips missing titles."""
    day_start = int(datetime.combine(_SAMPLE_DAY, time.min, tzinfo=_HN_TZ).timestamp())
    day_end = int(
        datetime.combine(date(2026, 11, 20), time.min, tzinfo=_HN_TZ).timestamp(),
    )
    payload = {
        "hits": [
            {
                "objectID": "101",
                "title": "Zero-Copy Ring Buffers",
                "url": "https://example.com/ringbuf",
                "points": 420,
                "num_comments": 88,
            },
            {
                "objectID": "102",
                "title": "Ask HN: Best local LLM setup?",
                "url": "",
                "points": None,
                "num_comments": None,
            },
            {
                "objectID": "   ",
                "title": "Blank ID Story",
                "points": 50,
            },
            {
                "objectID": "103",
                "title": None,
                "points": 10,
            },
        ],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/search"
        assert request.url.params["tags"] == "story"
        assert (
            request.url.params["numericFilters"]
            == f"created_at_i>={day_start},created_at_i<{day_end}"
        )
        assert request.url.params["hitsPerPage"] == "5"
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        stories = await HackerNewsSource(client=client).fetch_stories(
            _SAMPLE_DAY,
            limit=5,
        )

    assert stories == [
        Story(
            id="101",
            source="hackernews",
            title="Zero-Copy Ring Buffers",
            url="https://example.com/ringbuf",
            discussion_url="https://news.ycombinator.com/item?id=101",
            score=420,
            comment_count=88,
        ),
        Story(
            id="102",
            source="hackernews",
            title="Ask HN: Best local LLM setup?",
            url=None,
            discussion_url="https://news.ycombinator.com/item?id=102",
            score=0,
            comment_count=0,
        ),
    ]


async def test_hackernews_ranks_and_cleans_algolia_comments() -> None:
    """Offline Algolia Story comments rank by replies, strip HTML, and honor limit."""
    payload = {
        "id": 101,
        "children": [
            {
                "id": 201,
                "text": "Brief note.",
                "children": None,
            },
            {
                "id": 202,
                "text": None,
                "children": [{"id": 301}, {"id": 302}, {"id": 303}],
            },
            {
                "id": 203,
                "text": "Latency &amp; throughput.<p>Second <i>line</i>.",
                "children": [{"id": 304}, {"id": 305}],
            },
            {
                "id": 204,
                "text": "Trailing note.",
            },
        ],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/items/101"
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        comments = await HackerNewsSource(client=client).fetch_comments("101", limit=2)

    assert comments == [
        "Latency & throughput.\nSecond line.",
        "Brief note.",
    ]


async def test_hackernews_returns_empty_without_http_when_limit_non_positive() -> None:
    """Non-positive limits return [] immediately without issuing HTTP requests."""

    def _fail(_request: httpx.Request) -> httpx.Response:
        msg = "HTTP should not be called when limit <= 0"
        raise AssertionError(msg)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_fail)) as client:
        source = HackerNewsSource(client=client)
        assert await source.fetch_stories(_SAMPLE_DAY, limit=0) == []
        assert await source.fetch_comments("101", limit=0) == []


@pytest.mark.live
async def test_hackernews_fetch_stories_returns_live_stories(
    live_source: HackerNewsSource,
) -> None:
    """Fetching stories returns daily Hacker News Story metadata cleanly."""
    stories = await live_source.fetch_stories(_SAMPLE_DAY, limit=3)

    assert len(stories) == 3
    for story in stories:
        assert isinstance(story, Story)
        assert story.source == "hackernews"
        assert story.id
        assert story.title
        assert (
            story.discussion_url == f"https://news.ycombinator.com/item?id={story.id}"
        )
        assert story.score >= 0
        assert story.comment_count >= 0


@pytest.mark.live
async def test_hackernews_fetch_comments_returns_plain_text_comments(
    live_source: HackerNewsSource,
) -> None:
    """Fetching comments returns non-empty HTML-stripped top-level comments."""
    stories = await live_source.fetch_stories(_SAMPLE_DAY, limit=15)
    commented_story = next(story for story in stories if story.comment_count >= 3)

    comments = await live_source.fetch_comments(commented_story.id, limit=3)

    assert 1 <= len(comments) <= 3
    assert all(isinstance(comment, str) and comment.strip() for comment in comments)
    assert all("<p>" not in comment for comment in comments)


async def test_hackernews_raises_loudly_on_http_error_or_bad_payload() -> None:
    """Upstream HTTP errors and non-object JSON fail loudly instead of returning []."""
    http_err = httpx.MockTransport(
        lambda _request: httpx.Response(status_code=503, text="upstream down"),
    )
    async with httpx.AsyncClient(transport=http_err) as client:
        source = HackerNewsSource(client=client)
        with pytest.raises(httpx.HTTPStatusError):
            await source.fetch_stories(_SAMPLE_DAY, limit=3)
        with pytest.raises(httpx.HTTPStatusError):
            await source.fetch_comments("101", limit=3)

    null_json = httpx.MockTransport(
        lambda _request: httpx.Response(status_code=200, text="null"),
    )
    async with httpx.AsyncClient(transport=null_json) as client:
        source = HackerNewsSource(client=client)
        with pytest.raises(TypeError, match="Expected JSON object"):
            await source.fetch_stories(_SAMPLE_DAY, limit=3)
