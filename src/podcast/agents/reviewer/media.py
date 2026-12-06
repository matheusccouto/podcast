"""Stateless multimodal catastrophic-defect reviewer for Episode Cover and Audio."""

import base64
import logging
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, ConfigDict, Field, SecretStr

logger = logging.getLogger(__name__)

DEFAULT_REVIEWER_MODEL = "google/gemini-3.5-flash-lite"

_COVER_REVIEW_PROMPT = (
    "Inspect this podcast episode cover JPEG as a quality gate.\n"
    "Approve any coherent, full-bleed dark, textless editorial cover that "
    "reads cleanly at 50x50px; minor stylistic imperfections pass.\n"
    "Reject for any glaring defect:\n"
    "- Any outer border, white or light margin, picture frame, mat, or "
    "letterboxing instead of a full-bleed dark edge-to-edge background.\n"
    "- Visible words, letters, numbers, garbled typography, or watermarks.\n"
    "- Blank, corrupted, malformed, incoherent, or bizarrely disconnected "
    "imagery, or visual clutter/low contrast unreadable at 50x50px."
)

_AUDIO_REVIEW_PROMPT_TEMPLATE = (
    "Inspect this podcast episode MP3 (expected spoken language: {language}) "
    "as a catastrophic-defect gate.\n"
    "Approve any intelligible, complete dialogue in the expected language; "
    "minor pacing or prosody quirks pass.\n"
    "Reject ONLY for glaring catastrophic defects:\n"
    "- Truncated or abruptly cut-off speech.\n"
    "- Long unexpected dead silence (over 5 seconds).\n"
    "- Garbled, metallic, robotic, or unintelligible TTS noise.\n"
    "- Spoken in a different language than {language}."
)


class MediaReview(BaseModel):
    """Structured verdict from the stateless multimodal catastrophic-defect gate."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    approved: bool = Field(
        description="True unless a glaring catastrophic defect is present.",
    )
    defect: str = Field(
        default="",
        description=(
            "Short, concrete description of the catastrophic defect when "
            "rejected; empty when approved."
        ),
    )


class OpenRouterMediaReviewer:
    """Stateless multimodal catastrophic-defect gate for Cover JPEG and Audio MP3."""

    def __init__(
        self,
        *,
        api_key: SecretStr,
        model: str = DEFAULT_REVIEWER_MODEL,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        """Store reviewer model settings or an injected chat model for testing."""
        self.model = model
        self._chat_model: BaseChatModel = chat_model or ChatOpenRouter(
            model=model,
            api_key=api_key,
        )

    async def review_cover(
        self,
        jpeg_bytes: bytes,
        *,
        lead_story: str | None = None,
    ) -> MediaReview:
        """Inspect a generated Episode Cover JPEG for glaring defects."""
        if not jpeg_bytes:
            return MediaReview(approved=False, defect="Generated cover JPEG is empty.")
        prompt = _COVER_REVIEW_PROMPT
        if lead_story and lead_story.strip():
            prompt = (
                f"{prompt}\n"
                "- Artwork clearly unrelated to the episode's lead story: "
                f"{lead_story.strip()}."
            )
        return await self._review(
            prompt=prompt,
            block_type="image",
            mime_type="image/jpeg",
            media_bytes=jpeg_bytes,
            artifact_label="cover",
        )

    async def review_audio(
        self,
        mp3_bytes: bytes,
        *,
        language: str = "pt-BR",
    ) -> MediaReview:
        """Inspect a synthesized Episode Audio MP3 for catastrophic defects."""
        if not mp3_bytes:
            return MediaReview(approved=False, defect="Synthesized audio MP3 is empty.")
        return await self._review(
            prompt=_AUDIO_REVIEW_PROMPT_TEMPLATE.format(language=language),
            block_type="audio",
            mime_type="audio/mp3",
            media_bytes=mp3_bytes,
            artifact_label="audio",
        )

    async def _review(
        self,
        *,
        prompt: str,
        block_type: Literal["image", "audio"],
        mime_type: str,
        media_bytes: bytes,
        artifact_label: str,
    ) -> MediaReview:
        """Run one stateless multimodal HumanMessage review with structured output."""
        encoded = base64.b64encode(media_bytes).decode("ascii")
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": block_type,
                    "base64": encoded,
                    "mime_type": mime_type,
                },
            ],
        )
        structured = self._chat_model.with_structured_output(MediaReview)
        raw_result = await structured.ainvoke([message])
        verdict = (
            raw_result
            if isinstance(raw_result, MediaReview)
            else MediaReview.model_validate(raw_result)
        )
        logger.info(
            "Reviewed %s via %s: approved=%s%s",
            artifact_label,
            self.model,
            verdict.approved,
            f" ({verdict.defect})" if verdict.defect else "",
        )
        return verdict
