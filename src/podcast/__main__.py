"""CLI entrypoint for generating and publishing today's Episode."""

import asyncio
import logging
import sys
from datetime import UTC, date, datetime

import httpx
from pydantic import Field
from pydantic_settings import CliApp

from podcast.agents import PodcastContext, PodcastState, llm_config, podcast_graph
from podcast.cover import OpenRouterCoverGenerator
from podcast.feed import Feed
from podcast.fetcher import ExaFetcher
from podcast.models import Episode, Script, validate_persona_voices
from podcast.settings import Settings
from podcast.sources import HackerNewsSource
from podcast.tts import OpenRouterTTS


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
        audio, cover_bytes = await asyncio.gather(
            tts.synthesize(script.turns, title=script.title),
            cover_generator.generate(script),
        )

    return feed.publish(
        script,
        audio,
        cover_bytes=cover_bytes,
        personas=resolved.personas,
    )


class PodcastCLI(Settings):
    """Generate and publish a daily tech podcast Episode."""

    episode_date: date | None = Field(
        default=None,
        description="Target Episode date (YYYY-MM-DD, defaults to today UTC).",
    )

    def cli_cmd(self) -> None:
        """Run the daily Episode generation workflow and report the published output."""
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        episode = asyncio.run(run_daily(settings=self, today=self.episode_date))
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
