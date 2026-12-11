"""RSS 2.0 Feed publishing for Episode audio and metadata."""

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from email.utils import format_datetime
from importlib import resources
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin

from jinja2 import Environment
from pydantic import BaseModel, ConfigDict, Field

from podcast.models import Episode, Persona, Script, SynthesizedAudio
from podcast.settings import OWNER_EMAIL_PATTERN, Settings

logger = logging.getLogger(__name__)

_PUBLISH_TIME_UTC = time(hour=9, tzinfo=UTC)
_SPECIAL_PUBLISH_TIME_UTC = time(hour=12, tzinfo=UTC)
_RSS_TEMPLATE = Environment(autoescape=True, keep_trailing_newline=True).from_string(
    resources.files(__package__).joinpath("feed.xml").read_text("utf-8"),
)


@dataclass(frozen=True, slots=True)
class _FeedItem:
    """View model pairing an Episode with its formatted RSS guid and pubDate."""

    episode: Episode
    guid: str
    pub_date: str


def _format_transcript(
    script: Script,
    personas: tuple[Persona, Persona] | None = None,
) -> str:
    """Format Script turns as clean verbatim speaker-labeled text."""
    speaker_by_voice = (
        {persona.voice_id: persona.name for persona in personas}
        if personas is not None
        else {}
    )
    blocks = [
        f"{speaker_by_voice.get(turn.voice, turn.voice)}: {turn.text}"
        for turn in script.turns
    ]
    return "\n\n".join(blocks) + "\n"


class Feed(BaseModel):
    """RSS 2.0 Feed metadata and local distribution publisher."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    title: str
    description: str
    language: str
    author: str
    owner_email: str = Field(pattern=OWNER_EMAIL_PATTERN)
    category: str = "Technology"
    subcategory: str | None = "Tech News"
    podcast_type: Literal["episodic", "serial"] = "episodic"
    cover_path: str = "cover.jpg"
    base_url: str
    releases_base_url: str
    dist_dir: Path

    @property
    def cover_url(self) -> str:
        """Return the absolute public URL for the hosted Feed cover artwork."""
        return urljoin(f"{self.base_url.rstrip('/')}/", self.cover_path.lstrip("/"))

    @classmethod
    def from_settings(cls, settings: Settings) -> Feed:
        """Construct a Feed publisher from runtime application Settings."""
        return cls(
            title=settings.podcast_title,
            description=settings.podcast_description,
            language=settings.podcast_language,
            author=settings.podcast_author,
            owner_email=settings.podcast_owner_email,
            category=settings.podcast_category,
            subcategory=settings.podcast_subcategory,
            podcast_type=settings.podcast_type,
            cover_path=settings.podcast_cover_path,
            base_url=settings.podcast_base_url,
            releases_base_url=settings.podcast_releases_base_url,
            dist_dir=settings.podcast_dist_dir,
        )

    def recent_episodes(
        self,
        as_of: date,
        *,
        days: int = 7,
    ) -> list[Episode]:
        """Load Episodes published in `[as_of - days, as_of)`, ordered newest-first."""
        episodes_dir = self.dist_dir / "episodes"
        if not episodes_dir.is_dir():
            return []

        cutoff = as_of - timedelta(days=days)
        loaded = [
            Episode.model_validate_json(path.read_text(encoding="utf-8"))
            for path in episodes_dir.glob("*.json")
        ]
        recent = [
            episode for episode in loaded if cutoff <= episode.published_at < as_of
        ]
        recent.sort(
            key=lambda entry: (entry.published_at, entry.resolved_slug),
            reverse=True,
        )
        return recent

    def publish(
        self,
        script: Script,
        audio: SynthesizedAudio,
        cover_bytes: bytes | None = None,
        personas: tuple[Persona, Persona] | None = None,
    ) -> Episode:
        """Write Episode audio/transcript/cover/metadata and regenerate feed.xml."""
        slug = script.resolved_slug
        episodes_dir = self.dist_dir / "episodes"
        episodes_dir.mkdir(parents=True, exist_ok=True)
        base_prefix = f"{self.base_url.rstrip('/')}/"

        (episodes_dir / f"{slug}.mp3").write_bytes(audio.mp3_bytes)
        (episodes_dir / f"{slug}.txt").write_text(
            _format_transcript(script, personas),
            encoding="utf-8",
        )
        transcript_url = urljoin(base_prefix, f"episodes/{slug}.txt")

        cover_url: str | None = None
        if cover_bytes is not None:
            (episodes_dir / f"{slug}.jpg").write_bytes(cover_bytes)
            cover_url = urljoin(base_prefix, f"episodes/{slug}.jpg")

        releases_base = self.releases_base_url.rstrip("/")
        episode = Episode(
            published_at=script.published_at,
            title=script.title,
            summary=script.summary,
            audio_url=f"{releases_base}/{slug}.mp3",
            byte_length=len(audio.mp3_bytes),
            duration_seconds=audio.duration_seconds,
            kind=script.kind,
            slug=script.slug,
            cover_url=cover_url,
            transcript_url=transcript_url,
        )
        (episodes_dir / f"{slug}.json").write_text(
            episode.model_dump_json(indent=2),
            encoding="utf-8",
        )

        episodes = [
            Episode.model_validate_json(path.read_text(encoding="utf-8"))
            for path in episodes_dir.glob("*.json")
        ]
        episodes.sort(
            key=lambda entry: (entry.published_at, entry.resolved_slug),
            reverse=True,
        )

        feed_path = self.dist_dir / "feed.xml"
        feed_path.write_text(self._render_rss(episodes), encoding="utf-8")
        logger.info("Published %s (%d episodes in %s)", slug, len(episodes), feed_path)
        return episode

    def _render_rss(self, episodes: list[Episode]) -> str:
        """Render an iTunes-compatible RSS 2.0 XML document ordered newest-first."""
        base_url = self.base_url.rstrip("/")
        items = [
            _FeedItem(
                episode=episode,
                guid=f"{base_url}/episodes/{episode.resolved_slug}",
                pub_date=format_datetime(
                    datetime.combine(
                        episode.published_at,
                        _SPECIAL_PUBLISH_TIME_UTC
                        if episode.kind == "special"
                        else _PUBLISH_TIME_UTC,
                    ),
                    usegmt=True,
                ),
            )
            for episode in episodes
        ]
        return _RSS_TEMPLATE.render(
            feed=self,
            feed_url=f"{base_url}/feed.xml",
            cover_url=self.cover_url,
            items=items,
        )
