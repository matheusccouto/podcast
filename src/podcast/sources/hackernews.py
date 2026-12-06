"""Hacker News upstream Source backed by the Algolia HN Search API."""

import re
from contextlib import nullcontext
from datetime import date, datetime, timedelta
from html import unescape
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from podcast.models import Story

_DEFAULT_BASE_URL = "https://hn.algolia.com/api/v1"
_HN_TIMEZONE = ZoneInfo("America/Los_Angeles")
_REQUEST_TIMEOUT_SECONDS = 15.0
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class HackerNewsSource:
    """Collector for daily Hacker News Stories and comments via Algolia API."""

    def __init__(
        self,
        *,
        base_url: str = _DEFAULT_BASE_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """Configure the Algolia HN API base URL and optional shared HTTP client."""
        self.base_url = base_url.rstrip("/")
        self.client = client

    def _client_ctx(self) -> nullcontext[httpx.AsyncClient] | httpx.AsyncClient:
        """Return the injected shared client or a short-lived AsyncClient."""
        if self.client is not None:
            return nullcontext(self.client)
        return httpx.AsyncClient()

    async def _get_json(
        self,
        path: str,
        *,
        params: dict[str, str | int] | None = None,
    ) -> dict[str, Any]:
        """Issue one GET request against the Algolia HN API and decode JSON."""
        async with self._client_ctx() as active_client:
            response = await active_client.get(
                f"{self.base_url}/{path.lstrip('/')}",
                params=params,
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            return payload

    @staticmethod
    def _day_bounds(day: date) -> tuple[int, int]:
        """Return `[start, end)` Unix timestamps for `day` in Pacific time."""
        next_day = day + timedelta(days=1)
        start = datetime(day.year, day.month, day.day, tzinfo=_HN_TIMEZONE)
        end = datetime(next_day.year, next_day.month, next_day.day, tzinfo=_HN_TIMEZONE)
        return int(start.timestamp()), int(end.timestamp())

    @staticmethod
    def _parse_story(hit: dict[str, Any]) -> Story | None:
        """Convert one Algolia search hit into a Story, or None if incomplete."""
        raw_id = hit.get("objectID")
        raw_title = hit.get("title")
        if not raw_id or not isinstance(raw_title, str) or not raw_title.strip():
            return None
        story_id = str(raw_id)
        raw_url = hit.get("url")
        url = raw_url if isinstance(raw_url, str) and raw_url.strip() else None
        return Story(
            id=story_id,
            source="hackernews",
            title=raw_title,
            url=url,
            discussion_url=f"https://news.ycombinator.com/item?id={story_id}",
            score=int(hit.get("points") or 0),
            comment_count=int(hit.get("num_comments") or 0),
        )

    @staticmethod
    def _clean_comment(raw_html: str) -> str:
        """Strip HTML tags and unescape entities from an Algolia comment body."""
        return unescape(
            _HTML_TAG_RE.sub("", raw_html.replace("<p>", "\n")),
        ).strip()

    async def fetch_stories(self, day: date, limit: int = 30) -> list[Story]:
        """Return top Hacker News Stories submitted on Pacific `day`."""
        if limit <= 0:
            return []

        day_start, day_end = self._day_bounds(day)
        payload = await self._get_json(
            "search",
            params={
                "tags": "story",
                "numericFilters": f"created_at_i>={day_start},created_at_i<{day_end}",
                "hitsPerPage": limit,
            },
        )
        hits: list[dict[str, Any]] = payload.get("hits") or []
        stories = [
            story for hit in hits if (story := self._parse_story(hit)) is not None
        ]
        return stories[:limit]

    async def fetch_comments(self, story_id: str, limit: int = 15) -> list[str]:
        """Return top-level comments for a Story ordered by reply engagement."""
        if limit <= 0:
            return []

        payload = await self._get_json(f"items/{story_id}")
        children: list[dict[str, Any]] = payload.get("children") or []
        ranked_children = sorted(
            children,
            key=lambda child: len(child.get("children") or ()),
            reverse=True,
        )

        comments: list[str] = []
        for child in ranked_children:
            raw_text = child.get("text")
            if not isinstance(raw_text, str):
                continue
            cleaned = self._clean_comment(raw_text)
            if cleaned:
                comments.append(cleaned)
                if len(comments) >= limit:
                    break
        return comments
