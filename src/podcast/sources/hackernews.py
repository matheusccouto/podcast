"""Hacker News upstream Source using the Algolia Search and Firebase JSON APIs."""

import asyncio
import re
from contextlib import nullcontext
from datetime import UTC, date, datetime
from html import unescape
from typing import Any

import httpx

from podcast.models import Story

_DEFAULT_BASE_URL = "https://hacker-news.firebaseio.com/v0"
_DEFAULT_SEARCH_URL = "https://hn.algolia.com/api/v1/search"
_REQUEST_TIMEOUT_SECONDS = 15.0
_MAX_CONCURRENCY = 3
_SECONDS_PER_DAY = 86_400
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class HackerNewsSource:
    """Collector for daily Hacker News Stories (Algolia) and comments (Firebase)."""

    def __init__(
        self,
        *,
        base_url: str = _DEFAULT_BASE_URL,
        search_url: str = _DEFAULT_SEARCH_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """Configure Firebase/Algolia API URLs and optional shared HTTP client."""
        self.base_url = base_url.rstrip("/")
        self.search_url = search_url.rstrip("/")
        self.client = client

    def _client_ctx(self) -> nullcontext[httpx.AsyncClient] | httpx.AsyncClient:
        """Return the injected shared client or a short-lived AsyncClient."""
        if self.client is not None:
            return nullcontext(self.client)
        return httpx.AsyncClient()

    async def _fetch_items(
        self,
        client: httpx.AsyncClient,
        item_ids: list[int],
    ) -> list[dict[str, Any] | None]:
        """Fetch multiple Hacker News items concurrently under bounded concurrency."""
        semaphore = asyncio.Semaphore(_MAX_CONCURRENCY)

        async def _get(item_id: int) -> dict[str, Any] | None:
            async with semaphore:
                response = await client.get(
                    f"{self.base_url}/item/{item_id}.json",
                    timeout=_REQUEST_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                payload: dict[str, Any] | None = response.json()
                return payload

        return await asyncio.gather(*(_get(item_id) for item_id in item_ids))

    async def fetch_stories(self, day: date, limit: int = 30) -> list[Story]:
        """Return top Hacker News Stories submitted on UTC `day` via Algolia API."""
        if limit <= 0:
            return []

        day_start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
        day_end = day_start + _SECONDS_PER_DAY

        async with self._client_ctx() as active_client:
            response = await active_client.get(
                self.search_url,
                params={
                    "tags": "story",
                    "numericFilters": (
                        f"created_at_i>={day_start},created_at_i<{day_end}"
                    ),
                    "hitsPerPage": limit,
                },
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            hits: list[dict[str, Any]] = response.json().get("hits") or []

        stories: list[Story] = []
        for hit in hits:
            raw_id = hit.get("objectID")
            raw_title = hit.get("title")
            if not raw_id or not isinstance(raw_title, str) or not raw_title.strip():
                continue
            story_id = str(raw_id)
            raw_url = hit.get("url")
            url = raw_url if isinstance(raw_url, str) and raw_url.strip() else None
            stories.append(
                Story(
                    id=story_id,
                    source="hackernews",
                    title=raw_title,
                    url=url,
                    discussion_url=f"https://news.ycombinator.com/item?id={story_id}",
                    score=int(hit.get("points") or 0),
                    comment_count=int(hit.get("num_comments") or 0),
                ),
            )
            if len(stories) >= limit:
                break
        return stories

    async def fetch_comments(self, story_id: str, limit: int = 15) -> list[str]:
        """Return plain-text top-level comments for a Hacker News Story."""
        if limit <= 0:
            return []

        async with self._client_ctx() as active_client:
            entries = await self._fetch_items(active_client, [int(story_id)])
            story_entry = entries[0]
            if not story_entry:
                return []
            kid_ids = [int(kid) for kid in story_entry.get("kids", [])][: limit * 2]
            comment_entries = await self._fetch_items(active_client, kid_ids)

        comments: list[str] = []
        for entry in comment_entries:
            if not entry or entry.get("dead") or entry.get("deleted"):
                continue
            raw_text = entry.get("text")
            if not isinstance(raw_text, str):
                continue
            cleaned = unescape(
                _HTML_TAG_RE.sub("", raw_text.replace("<p>", "\n")),
            ).strip()
            if not cleaned:
                continue
            comments.append(cleaned)
            if len(comments) >= limit:
                break
        return comments
