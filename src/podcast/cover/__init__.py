"""Single-shot per-Episode AI cover generation via OpenRouter and ffmpeg."""

import base64
import binascii
import logging
import mimetypes
import shutil
from contextlib import nullcontext
from importlib import resources
from pathlib import Path

import httpx
from ffmpeg.asyncio import FFmpeg
from jinja2 import Environment
from pydantic import SecretStr

from podcast.models import Script

logger = logging.getLogger(__name__)


def _default_reference_cover() -> Path:
    """Resolve the master cover asset independent of current working directory."""
    repo_cover = Path(__file__).resolve().parents[3] / "static" / "cover.jpg"
    return repo_cover if repo_cover.is_file() else Path("static/cover.jpg")


COVER_SIZE = 1400
DEFAULT_COVER_MODEL = "google/gemini-nano-banana-3"
DEFAULT_REFERENCE_COVER = _default_reference_cover()
_REQUEST_TIMEOUT_SECONDS = 180.0
_PROMPT_TEMPLATE = Environment(
    autoescape=False,  # noqa: S701
    keep_trailing_newline=True,
).from_string(
    resources.files(__package__).joinpath("prompt.md").read_text("utf-8"),
)


def format_cover_prompt(
    script: Script,
    *,
    retry_guidance: str | None = None,
) -> str:
    """Render the language-agnostic Episode cover prompt from Script metadata."""
    lead = script.segments[0]
    prompt = _PROMPT_TEMPLATE.render(
        title=script.title,
        summary=script.summary,
        lead_title=lead.title,
        lead_facts=lead.key_facts,
    ).strip()
    if retry_guidance and retry_guidance.strip():
        prompt = (
            f"{prompt}\n\n"
            "## Retry Correction\n\n"
            f"Previous attempt failed quality check: {retry_guidance.strip()}. "
            "Generate a clean replacement that resolves this defect."
        )
    return prompt


def _encode_reference_data_url(path: Path) -> str:
    """Read a local reference cover image and encode it as a base64 data URL."""
    raw_bytes = path.read_bytes()
    if not raw_bytes:
        msg = f"Reference cover image is empty: {path}"
        raise ValueError(msg)
    mime_type, _ = mimetypes.guess_type(path.name)
    resolved_mime = mime_type or "image/jpeg"
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{resolved_mime};base64,{encoded}"


class OpenRouterCoverGenerator:
    """Generates a 1400x1400 JPEG Episode cover in one OpenRouter API call."""

    def __init__(
        self,
        *,
        api_key: SecretStr,
        model: str = DEFAULT_COVER_MODEL,
        reference_cover_path: Path = DEFAULT_REFERENCE_COVER,
        base_url: str = "https://openrouter.ai/api/v1",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """Store OpenRouter credentials, image model, master cover path, and client."""
        self.api_key = api_key
        self.model = model
        self.reference_cover_path = reference_cover_path
        self.base_url = base_url.rstrip("/")
        self.client = client

    async def generate(
        self,
        script: Script,
        *,
        retry_guidance: str | None = None,
    ) -> bytes:
        """Generate and normalize a 1400x1400 JPEG cover for the given Script."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            msg = "ffmpeg binary not found in PATH"
            raise FileNotFoundError(msg)

        reference_data_url = _encode_reference_data_url(self.reference_cover_path)
        prompt = format_cover_prompt(script, retry_guidance=retry_guidance)

        ctx = (
            nullcontext(self.client) if self.client is not None else httpx.AsyncClient()
        )
        async with ctx as active_client:
            raw_image_bytes = await self._request_cover_image(
                active_client,
                prompt=prompt,
                reference_data_url=reference_data_url,
            )

        jpeg_bytes = await self._normalize_jpeg(
            ffmpeg_bin=ffmpeg_bin,
            image_bytes=raw_image_bytes,
        )
        logger.info(
            "Generated %dx%d JPEG cover (%d bytes) for %s via %s",
            COVER_SIZE,
            COVER_SIZE,
            len(jpeg_bytes),
            script.published_at.isoformat(),
            self.model,
        )
        return jpeg_bytes

    async def _request_cover_image(
        self,
        client: httpx.AsyncClient,
        *,
        prompt: str,
        reference_data_url: str,
    ) -> bytes:
        """Call OpenRouter POST /api/v1/images once and extract raw image bytes."""
        payload: dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "input_references": [
                {
                    "type": "image_url",
                    "image_url": {"url": reference_data_url},
                },
            ],
            "aspect_ratio": "1:1",
            "resolution": "1K",
            "n": 1,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        response = await client.post(
            f"{self.base_url}/images",
            headers=headers,
            json=payload,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body = response.json()

        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            msg = f"OpenRouter image response missing data items: {body!r}"
            raise ValueError(msg)

        first = data[0]
        b64_json = first.get("b64_json")
        if isinstance(b64_json, str) and b64_json:
            try:
                image_bytes = base64.b64decode(b64_json, validate=True)
            except (binascii.Error, ValueError) as exc:
                msg = "Invalid base64 image payload returned by OpenRouter."
                raise ValueError(msg) from exc
            if not image_bytes:
                msg = "Empty image bytes decoded from OpenRouter b64_json."
                raise ValueError(msg)
            return image_bytes

        image_url = first.get("url")
        if isinstance(image_url, str) and image_url:
            download = await client.get(
                image_url,
                follow_redirects=True,
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
            download.raise_for_status()
            if not download.content:
                msg = f"Empty image bytes downloaded from {image_url!r}."
                raise ValueError(msg)
            return download.content

        msg = "OpenRouter image response item contained neither b64_json nor url."
        raise ValueError(msg)

    @staticmethod
    async def _normalize_jpeg(*, ffmpeg_bin: str, image_bytes: bytes) -> bytes:
        """Resize/crop any raster image to an exact 1400x1400 baseline JPEG."""
        vf = (
            f"scale={COVER_SIZE}:{COVER_SIZE}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={COVER_SIZE}:{COVER_SIZE}"
        )
        ffmpeg = (
            FFmpeg(executable=ffmpeg_bin)
            .option("y")
            .input("pipe:0")
            .output(
                "pipe:1",
                {"q:v": 2},
                vf=vf,
                vframes=1,
                pix_fmt="yuvj420p",
                f="image2pipe",
                vcodec="mjpeg",
            )
        )
        jpeg_bytes = await ffmpeg.execute(image_bytes)
        if not jpeg_bytes:
            msg = "ffmpeg produced empty JPEG output when normalizing cover image."
            raise ValueError(msg)
        return jpeg_bytes
