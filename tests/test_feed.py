"""Tests for RSS 2.0 Feed publishing and iTunes metadata contract."""

import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from podcast.feed import Feed
from podcast.models import Script, Segment, SpeechTurn, SynthesizedAudio
from podcast.settings import Settings

_NS = {
    "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
    "atom": "http://www.w3.org/2005/Atom",
}
_PODCAST_ENV_VARS = (
    "PODCAST_TITLE",
    "PODCAST_DESCRIPTION",
    "PODCAST_LANGUAGE",
    "PODCAST_AUTHOR",
    "PODCAST_OWNER_EMAIL",
    "PODCAST_CATEGORY",
    "PODCAST_SUBCATEGORY",
    "PODCAST_TYPE",
    "PODCAST_COVER_PATH",
    "PODCAST_BASE_URL",
    "PODCAST_RELEASES_BASE_URL",
    "PODCAST_DIST_DIR",
)


@pytest.fixture
def clean_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Settings:
    """Build default Settings isolated from host PODCAST_* environment variables."""
    for name in _PODCAST_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return Settings(
        _env_file=None,
        openrouter_api_key="test-openrouter-key",
        exa_api_key="test-exa-key",
        podcast_owner_email="owner@example.com",
        podcast_base_url="https://example.github.io/podcast",
        podcast_releases_base_url="https://github.com/u/r/releases/download/episodes",
        podcast_dist_dir=tmp_path / "dist",
    )


@pytest.fixture
def feed(clean_settings: Settings) -> Feed:
    """Create a Feed publisher from isolated default Settings."""
    return Feed.from_settings(clean_settings)


@pytest.fixture
def make_script(sample_turns: list[SpeechTurn]) -> Callable[[date, str], Script]:
    """Return a factory creating minimal valid two-turn Scripts for test dates."""

    def _build(published_at: date, title: str) -> Script:
        """Build a two-turn Script with one verified lead Segment."""
        return Script(
            published_at=published_at,
            title=title,
            summary="Resumo tecnico do dia.",
            language="pt-BR",
            segments=[
                Segment(
                    story_id="123",
                    title=title,
                    url="https://example.com/story",
                    key_facts=["Fact one verified in Story."],
                ),
            ],
            turns=sample_turns,
        )

    return _build


def test_default_feed_settings_identity(clean_settings: Settings) -> None:
    """Default Settings brand the Feed as Daily Diff em Português."""
    assert clean_settings.podcast_title == "Daily Diff em Português"
    assert clean_settings.podcast_language == "pt-BR"
    assert clean_settings.podcast_category == "Technology"
    assert clean_settings.podcast_subcategory == "Tech News"
    assert clean_settings.podcast_type == "episodic"
    assert clean_settings.podcast_cover_path == "cover.jpg"


@pytest.mark.parametrize("bad_email", [None, "", "   ", "not-an-email", "a@b"])
def test_settings_rejects_missing_or_invalid_owner_email(
    monkeypatch: pytest.MonkeyPatch,
    bad_email: str | None,
) -> None:
    """Settings fails loudly when PODCAST_OWNER_EMAIL is missing or malformed."""
    if bad_email is None:
        monkeypatch.delenv("PODCAST_OWNER_EMAIL", raising=False)
    else:
        monkeypatch.setenv("PODCAST_OWNER_EMAIL", bad_email)
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            openrouter_api_key="test-openrouter-key",
            exa_api_key="test-exa-key",
        )


@pytest.mark.parametrize(
    ("base_url", "cover_path", "expected"),
    [
        (
            "https://example.github.io/podcast",
            "cover.jpg",
            "https://example.github.io/podcast/cover.jpg",
        ),
        (
            "https://example.github.io/podcast/",
            "/cover.jpg",
            "https://example.github.io/podcast/cover.jpg",
        ),
        (
            "https://example.github.io/podcast",
            "https://cdn.example.com/art/cover.jpg",
            "https://cdn.example.com/art/cover.jpg",
        ),
    ],
)
def test_feed_cover_url_resolution(
    feed: Feed,
    base_url: str,
    cover_path: str,
    expected: str,
) -> None:
    """Feed.cover_url preserves base_url subpaths and supports absolute cover URLs."""
    custom = feed.model_copy(
        update={"base_url": base_url, "cover_path": cover_path},
    )
    assert custom.cover_url == expected


def test_feed_publish_writes_artifacts_and_renders_valid_itunes_rss(
    feed: Feed,
    make_script: Callable[[date, str], Script],
    tmp_path: Path,
) -> None:
    """Feed.publish writes artifacts and renders a valid iTunes RSS 2.0 document."""
    dist_dir = tmp_path / "dist"
    ep1 = feed.publish(
        make_script(date(2026, 11, 14), "Dia Um"),
        SynthesizedAudio(mp3_bytes=b"ID3day1audio", duration_seconds=310),
    )
    ep2 = feed.publish(
        make_script(date(2026, 11, 15), "Dia Dois & Kernel"),
        SynthesizedAudio(mp3_bytes=b"ID3day2audio", duration_seconds=420),
    )

    assert (dist_dir / "episodes" / "2026-11-15.mp3").read_bytes() == b"ID3day2audio"
    assert (dist_dir / "episodes" / "2026-11-15.json").exists()
    assert (
        ep1.audio_url
        == "https://github.com/u/r/releases/download/episodes/2026-11-14.mp3"
    )
    assert ep2.duration_seconds == 420
    assert ep2.byte_length == len(b"ID3day2audio")

    rss_xml = (dist_dir / "feed.xml").read_text(encoding="utf-8")
    root = ET.fromstring(rss_xml)  # noqa: S314
    channel = root.find("channel")
    assert channel is not None

    assert channel.findtext("title") == "Daily Diff em Português"
    assert channel.findtext("language") == "pt-BR"
    assert channel.findtext("itunes:author", namespaces=_NS) == "Matheus Couto"
    assert channel.findtext("itunes:type", namespaces=_NS) == "episodic"
    assert channel.findtext("itunes:explicit", namespaces=_NS) == "false"

    owner = channel.find("itunes:owner", namespaces=_NS)
    assert owner is not None
    assert owner.findtext("itunes:name", namespaces=_NS) == "Matheus Couto"
    assert owner.findtext("itunes:email", namespaces=_NS) == "owner@example.com"

    image = channel.find("itunes:image", namespaces=_NS)
    assert image is not None
    assert image.attrib["href"] == "https://example.github.io/podcast/cover.jpg"

    category = channel.find("itunes:category", namespaces=_NS)
    assert category is not None
    assert category.attrib["text"] == "Technology"
    subcategory = category.find("itunes:category", namespaces=_NS)
    assert subcategory is not None
    assert subcategory.attrib["text"] == "Tech News"

    atom_link = channel.find("atom:link", namespaces=_NS)
    assert atom_link is not None
    assert atom_link.attrib["href"] == "https://example.github.io/podcast/feed.xml"

    items = channel.findall("item")
    assert [item.findtext("title") for item in items] == [
        "Dia Dois & Kernel",
        "Dia Um",
    ]
    assert "<title>Dia Dois &amp; Kernel</title>" in rss_xml

    first_item = items[0]
    assert first_item.findtext("description") == "Resumo tecnico do dia."
    assert "https://example.com/story" not in (first_item.findtext("description") or "")
    enclosure = first_item.find("enclosure")
    assert enclosure is not None
    assert enclosure.attrib["type"] == "audio/mpeg"
    assert enclosure.attrib["length"] == str(len(b"ID3day2audio"))


def test_feed_renders_single_category_when_subcategory_is_none(
    clean_settings: Settings,
    make_script: Callable[[date, str], Script],
    tmp_path: Path,
) -> None:
    """Feed omits nested subcategory tag when subcategory is None and escapes text."""
    custom = Feed.from_settings(clean_settings).model_copy(
        update={
            "category": "Science & Medicine",
            "subcategory": None,
            "dist_dir": tmp_path / "dist-single-cat",
        },
    )
    custom.publish(
        make_script(date(2026, 11, 16), "Single Category"),
        SynthesizedAudio(mp3_bytes=b"ID3audio", duration_seconds=60),
    )

    rss_xml = (tmp_path / "dist-single-cat" / "feed.xml").read_text(encoding="utf-8")
    root = ET.fromstring(rss_xml)  # noqa: S314
    category = root.find("channel/itunes:category", namespaces=_NS)
    assert category is not None
    assert category.attrib["text"] == "Science & Medicine"
    assert category.find("itunes:category", namespaces=_NS) is None


def test_feed_publish_writes_episode_cover_and_renders_item_itunes_image(
    feed: Feed,
    make_script: Callable[[date, str], Script],
    tmp_path: Path,
) -> None:
    """Feed.publish saves Episode JPEGs and emits <item><itunes:image> when set."""
    dist_dir = tmp_path / "dist"
    cover_bytes = b"\xff\xd8\xffepisode-cover-jpeg"

    ep_without_cover = feed.publish(
        make_script(date(2026, 11, 14), "Sem Capa"),
        SynthesizedAudio(mp3_bytes=b"ID3day1", duration_seconds=200),
    )
    ep_with_cover = feed.publish(
        make_script(date(2026, 11, 15), "Com Capa"),
        SynthesizedAudio(mp3_bytes=b"ID3day2", duration_seconds=240),
        cover_bytes=cover_bytes,
    )

    assert ep_without_cover.cover_url is None
    assert not (dist_dir / "episodes" / "2026-11-14.jpg").exists()
    assert (dist_dir / "episodes" / "2026-11-15.jpg").read_bytes() == cover_bytes
    assert (
        ep_with_cover.cover_url
        == "https://example.github.io/podcast/episodes/2026-11-15.jpg"
    )

    rss_xml = (dist_dir / "feed.xml").read_text(encoding="utf-8")
    root = ET.fromstring(rss_xml)  # noqa: S314
    items = root.findall("channel/item")
    assert len(items) == 2

    newest_image = items[0].find("itunes:image", namespaces=_NS)
    assert newest_image is not None
    assert (
        newest_image.attrib["href"]
        == "https://example.github.io/podcast/episodes/2026-11-15.jpg"
    )
    assert items[1].find("itunes:image", namespaces=_NS) is None
