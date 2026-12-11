"""Application configuration and Persona definitions."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, CliSuppress, SettingsConfigDict

from podcast.models import Persona
from podcast.personas import load_persona_soul

OWNER_EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


def _default_static_asset(filename: str) -> Path:
    """Resolve a repository static asset independent of current working directory."""
    repo_asset = Path(__file__).resolve().parents[2] / "static" / filename
    return repo_asset if repo_asset.is_file() else Path("static") / filename


DEFAULT_INTRO_PATH = _default_static_asset("intro.mp3")
DEFAULT_OUTRO_PATH = _default_static_asset("outro.mp3")


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables, `.env`, or CLI flags."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        cli_kebab_case=True,
    )

    openrouter_api_key: CliSuppress[SecretStr]
    exa_api_key: CliSuppress[SecretStr]
    curator_model: str = Field(
        default="jev-1.14",
        description="OpenRouter System One model ID for Curator ranking.",
    )
    llm_model: str = Field(
        default="deepseek/deepseek-v4.1-flash",
        description="OpenRouter LLM model ID.",
    )
    tts_model: str = Field(
        default="google/gemini-3.8-flash-tts",
        description="OpenRouter TTS model ID.",
    )
    cover_model: str = Field(
        default="google/gemini-nano-banana-3",
        description="OpenRouter image model ID for per-Episode cover generation.",
    )
    reviewer_model: str = Field(
        default="google/gemini-3.5-flash-lite",
        description="OpenRouter multimodal model ID for catastrophic media review.",
    )
    podcast_language: str = Field(
        default="pt-BR",
        description="Target spoken Episode language (e.g. pt-BR).",
    )
    podcast_title: str = Field(
        default="Daily Diff em Português",
        description="RSS Feed title.",
    )
    podcast_description: str = Field(
        default=(
            "Seu resumo diário de tecnologia, engenharia e IA em menos de 10 "
            "minutos. Curado, roteirizado e narrado por inteligência artificial."
        ),
        description="RSS Feed description.",
    )
    podcast_author: str = Field(
        default="Matheus Couto",
        description="RSS iTunes author and owner name.",
    )
    podcast_owner_email: str = Field(
        pattern=OWNER_EMAIL_PATTERN,
        description="RSS iTunes owner email address for directory verification.",
    )
    podcast_category: str = Field(
        default="Technology",
        description="Primary RSS iTunes category.",
    )
    podcast_subcategory: str | None = Field(
        default="Tech News",
        description="Optional nested RSS iTunes subcategory.",
    )
    podcast_type: Literal["episodic", "serial"] = Field(
        default="episodic",
        description="RSS iTunes Feed type (`episodic` or `serial`).",
    )
    podcast_cover_path: str = Field(
        default="cover.jpg",
        description="Relative path (or URL) to the hosted Feed cover artwork.",
    )
    podcast_base_url: str = Field(
        default="http://localhost:8000",
        description="Public base URL hosting feed.xml.",
    )
    podcast_releases_base_url: str = Field(
        default="http://localhost:8000/episodes",
        description="Public base URL hosting Episode MP3 assets.",
    )
    podcast_dist_dir: Path = Field(
        default=Path("dist"),
        description="Output directory for published RSS Feed and Episode files.",
    )
    podcast_intro_path: Path | None = Field(
        default=DEFAULT_INTRO_PATH,
        description="Optional path to static intro stinger audio (empty to disable).",
    )
    podcast_outro_path: Path | None = Field(
        default=DEFAULT_OUTRO_PATH,
        description="Optional path to static outro stinger audio (empty to disable).",
    )
    persona_a_voice_id: CliSuppress[str] = "Charon"
    persona_b_voice_id: CliSuppress[str] = "Aoede"

    @field_validator("podcast_intro_path", "podcast_outro_path", mode="before")
    @classmethod
    def _empty_stinger_path_to_none(cls, value: object) -> object:
        """Treat empty or whitespace-only stinger path values as disabled (None)."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def personas(self) -> tuple[Persona, Persona]:
        """Return the two configured co-speaker Personas."""
        return (
            Persona(
                name="Carlos",
                role=(
                    "Senior systems engineer and pragmatic skeptic who "
                    "interrogates hype, traces incentives, and asks who pays "
                    "the second-order cost"
                ),
                tone="Measured, sharp, dry deadpan humor, curious rather than cynical",
                voice_id=self.persona_a_voice_id,
                soul=load_persona_soul("carlos"),
            ),
            Persona(
                name="Alice",
                role=(
                    "AI and developer-tools builder who spots why a "
                    "breakthrough matters, unpacks complex mechanisms clearly, "
                    "and brings hands-on curiosity"
                ),
                tone=(
                    "Warm, breezy, quick-witted storyteller with contagious "
                    "energy and plain-spoken clarity"
                ),
                voice_id=self.persona_b_voice_id,
                soul=load_persona_soul("alice"),
            ),
        )
