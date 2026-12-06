"""CLI entrypoint for generating and publishing today's Episode."""

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime

import httpx
from pydantic import Field, field_validator
from pydantic_settings import CliApp, CliPositionalArg

from podcast.agents import PodcastContext, PodcastState, llm_config, podcast_graph
from podcast.agents.reviewer.media import MediaReview, OpenRouterMediaReviewer
from podcast.cover import OpenRouterCoverGenerator
from podcast.feed import Feed
from podcast.fetcher import ExaFetcher
from podcast.models import Episode, Script, validate_persona_voices
from podcast.settings import Settings
from podcast.sources import HackerNewsSource
from podcast.tts import OpenRouterTTS

logger = logging.getLogger(__name__)

_MEDIA_MAX_RETRIES = 1


async def _generate_with_gate[T](
    *,
    artifact: str,
    generate: Callable[[str | None], Awaitable[T]],
    review: Callable[[T], Awaitable[MediaReview]],
    max_retries: int = _MEDIA_MAX_RETRIES,
) -> T:
    """Generate media and gate it with bounded catastrophic-defect retries."""
    retry_guidance: str | None = None
    total_attempts = max_retries + 1
    last_defect = "unspecified catastrophic defect"

    for attempt in range(1, total_attempts + 1):
        candidate = await generate(retry_guidance)
        verdict = await review(candidate)
        if verdict.approved:
            return candidate
        last_defect = verdict.defect or last_defect
        if attempt < total_attempts:
            logger.warning(
                "%s failed catastrophic review on attempt %d/%d (%s); retrying once.",
                artifact,
                attempt,
                total_attempts,
                last_defect,
            )
            retry_guidance = last_defect

    msg = (
        f"{artifact} failed catastrophic review after {total_attempts} "
        f"attempts: {last_defect}"
    )
    raise RuntimeError(msg)


async def run_daily(
    settings: Settings | None = None,
    *,
    today: date | None = None,
) -> Episode:
    """Execute daily curation, scriptwriting, TTS, cover art, and publishing."""
    resolved = settings or Settings()
    validate_persona_voices(resolved.personas)
    target_date = today or datetime.now(UTC).date()
    feed = Feed.from_settings(resolved)
    recent_episodes = feed.recent_episodes(target_date)

    async with httpx.AsyncClient() as client:
        result = await podcast_graph.ainvoke(
            PodcastState(episode_date=target_date),
            context=PodcastContext(
                personas=resolved.personas,
                openrouter_api_key=resolved.openrouter_api_key,
                curator_model=resolved.curator_model,
                language=resolved.podcast_language,
                source=HackerNewsSource(client=client),
                fetcher=ExaFetcher(api_key=resolved.exa_api_key, client=client),
                recent_episodes=recent_episodes,
                client=client,
            ),
            config=llm_config(
                model=resolved.llm_model,
                api_key=resolved.openrouter_api_key,
            ),
        )
        script: Script = result["script"]

        tts = OpenRouterTTS(
            api_key=resolved.openrouter_api_key,
            model=resolved.tts_model,
            intro_path=resolved.podcast_intro_path,
            outro_path=resolved.podcast_outro_path,
            client=client,
        )
        cover_generator = OpenRouterCoverGenerator(
            api_key=resolved.openrouter_api_key,
            model=resolved.cover_model,
            client=client,
        )
        media_reviewer = OpenRouterMediaReviewer(
            api_key=resolved.openrouter_api_key,
            model=resolved.reviewer_model,
        )
        audio, cover_bytes = await asyncio.gather(
            _generate_with_gate(
                artifact="Audio",
                generate=lambda _guidance: tts.synthesize(
                    script.turns,
                    title=script.title,
                ),
                review=lambda synthesized: media_reviewer.review_audio(
                    synthesized.mp3_bytes,
                    language=script.language,
                ),
            ),
            _generate_with_gate(
                artifact="Cover",
                generate=lambda guidance: cover_generator.generate(
                    script,
                    retry_guidance=guidance,
                ),
                review=lambda jpeg: media_reviewer.review_cover(
                    jpeg,
                    lead_story=f"{script.segments[0].title} — {script.title}",
                ),
            ),
        )

    return feed.publish(
        script,
        audio,
        cover_bytes=cover_bytes,
        personas=resolved.personas,
    )


def _resolve_episode_date(value: datetime | None) -> date | None:
    """Extract the UTC calendar date from an optional naive or aware datetime."""
    if value is None:
        return None
    if value.tzinfo is not None:
        return value.astimezone(UTC).date()
    return value.date()


class PodcastCLI(Settings):
    """Generate and publish a daily tech podcast Episode."""

    episode_date: CliPositionalArg[datetime | None] = Field(
        default=None,
        description=(
            "Target Episode date or timestamp (YYYY-MM-DD, ISO-8601, or "
            "Unix epoch; defaults to today UTC)."
        ),
    )

    @field_validator("episode_date", mode="before")
    @classmethod
    def _normalize_episode_date(cls, value: object) -> object:
        """Strip whitespace and treat empty or blank inputs as unset (None)."""
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    def cli_cmd(self) -> None:
        """Run the daily Episode generation workflow and report the published output."""
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        episode = asyncio.run(
            run_daily(settings=self, today=_resolve_episode_date(self.episode_date)),
        )
        sys.stdout.write(
            f"Published {episode.published_at.isoformat()} "
            f"({episode.duration_seconds}s, {episode.byte_length} bytes): "
            f"{episode.title}\n",
        )


def main() -> None:
    """Run the CLI entrypoint."""
    CliApp.run(PodcastCLI)


if __name__ == "__main__":
    main()
