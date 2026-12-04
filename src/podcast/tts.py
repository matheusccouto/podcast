"""Multi-speaker TTS synthesis via OpenRouter and MP3 encoding."""

import asyncio
import logging
import re
import shutil
import tempfile
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import httpx
from ffmpeg.asyncio import FFmpeg
from pydantic import SecretStr

from podcast.models import SpeechTurn, SynthesizedAudio

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_SECONDS = 180.0
_BATCH_PAUSE_SECONDS = 0.15
_INTRO_PAUSE_SECONDS = 0.3
_OUTRO_PAUSE_SECONDS = 0.6
_DEFAULT_MAX_BATCH_CHARS = 2_400
_LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"
_STINGER_FORMAT_FILTER = "aresample=48000,aformat=channel_layouts=stereo"
_RATE_RE = re.compile(r"rate=(\d+)")
_CHANNELS_RE = re.compile(r"channels=(\d+)")


class OpenRouterTTS:
    """Synthesizes multi-speaker SpeechTurns via OpenRouter and encodes MP3."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        api_key: SecretStr,
        model: str = "google/gemini-3.8-flash-tts",
        base_url: str = "https://openrouter.ai/api/v1",
        max_batch_chars: int = _DEFAULT_MAX_BATCH_CHARS,
        intro_path: Path | None = None,
        outro_path: Path | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """Store OpenRouter credentials, TTS model, optional stingers, and client."""
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_batch_chars = max_batch_chars
        self.intro_path = intro_path
        self.outro_path = outro_path
        self.client = client

    def _batch_turns(self, turns: Sequence[SpeechTurn]) -> list[list[SpeechTurn]]:
        """Group consecutive turns into multi-turn dialogue batches under char limit."""
        batches: list[list[SpeechTurn]] = []
        current: list[SpeechTurn] = []
        current_chars = 0

        for turn in turns:
            turn_chars = len(turn.text) + len(turn.instructions or "")
            if current and current_chars + turn_chars > self.max_batch_chars:
                batches.append(current)
                current = [turn]
                current_chars = turn_chars
            else:
                current.append(turn)
                current_chars += turn_chars

        if current:
            batches.append(current)
        return batches

    async def synthesize(
        self,
        turns: Sequence[SpeechTurn],
        *,
        title: str,
    ) -> SynthesizedAudio:
        """Synthesize multi-turn dialogue batches, join PCM, and encode MP3."""
        if not turns:
            msg = "Cannot synthesize an empty SpeechTurn list."
            raise ValueError(msg)
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            msg = "ffmpeg binary not found in PATH"
            raise FileNotFoundError(msg)
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin is None:
            msg = "ffprobe binary not found in PATH"
            raise FileNotFoundError(msg)
        for label, path in (("intro", self.intro_path), ("outro", self.outro_path)):
            if path is not None and not path.is_file():
                msg = f"Configured {label} stinger file not found: {path}"
                raise FileNotFoundError(msg)

        batches = self._batch_turns(turns)
        pcm_chunks: list[bytes] = []
        audio_format: tuple[int, int] | None = None
        ctx = (
            nullcontext(self.client) if self.client is not None else httpx.AsyncClient()
        )
        async with ctx as active_client:
            for batch in batches:
                chunk, sample_rate, channels = await self._request_batch_pcm(
                    active_client,
                    batch,
                )
                if audio_format is None:
                    audio_format = (sample_rate, channels)
                elif audio_format != (sample_rate, channels):
                    msg = (
                        f"Inconsistent PCM format across batches: expected "
                        f"{audio_format}, got {(sample_rate, channels)}"
                    )
                    raise ValueError(msg)
                pcm_chunks.append(chunk)

        assert audio_format is not None  # noqa: S101
        sample_rate, channels = audio_format
        pause = b"\x00" * (int(sample_rate * _BATCH_PAUSE_SECONDS) * channels * 2)
        pcm_bytes = pause.join(pcm_chunks)
        mp3_bytes, duration_seconds = await self._encode_mp3(
            media_bins=(ffmpeg_bin, ffprobe_bin),
            pcm_bytes=pcm_bytes,
            audio_format=audio_format,
            title=title,
        )
        logger.info(
            "Synthesized %d turns in %d batch(es) into %ds MP3 (%d bytes) via %s",
            len(turns),
            len(batches),
            duration_seconds,
            len(mp3_bytes),
            self.model,
        )
        return SynthesizedAudio(mp3_bytes=mp3_bytes, duration_seconds=duration_seconds)

    async def _request_batch_pcm(
        self,
        client: httpx.AsyncClient,
        batch: Sequence[SpeechTurn],
    ) -> tuple[bytes, int, int]:
        """Request raw PCM bytes for a multi-turn dialogue batch."""
        payload: dict[str, object] = {
            "model": self.model,
            "input": [turn.model_dump(exclude_none=True) for turn in batch],
            "response_format": "pcm",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        response = await client.post(
            f"{self.base_url}/audio/speech",
            headers=headers,
            json=payload,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        pcm_bytes = response.content
        content_type = response.headers.get("content-type", "")

        rate_match = _RATE_RE.search(content_type)
        channels_match = _CHANNELS_RE.search(content_type)
        if rate_match is None or channels_match is None:
            msg = (
                "Missing PCM rate or channels in TTS Content-Type header: "
                f"{content_type!r}"
            )
            raise ValueError(msg)

        sample_rate = int(rate_match.group(1))
        channels = int(channels_match.group(1))
        if sample_rate <= 0 or channels <= 0 or not pcm_bytes:
            msg = (
                "Invalid empty PCM audio or audio format parameters: "
                f"rate={sample_rate}, channels={channels}, bytes={len(pcm_bytes)}"
            )
            raise ValueError(msg)
        return pcm_bytes, sample_rate, channels

    async def _encode_mp3(
        self,
        *,
        media_bins: tuple[str, str],
        pcm_bytes: bytes,
        audio_format: tuple[int, int],
        title: str,
    ) -> tuple[bytes, int]:
        """Encode PCM (with optional stingers) into -16 LUFS ID3v2.3 MP3 via ffmpeg."""
        ffmpeg_bin, ffprobe_bin = media_bins
        sample_rate, channels = audio_format
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "episode.mp3"
            ffmpeg = (
                FFmpeg(executable=ffmpeg_bin)
                .option("y")
                .input("pipe:0", f="s16le", ar=sample_rate, ac=channels)
            )
            if self.intro_path is None and self.outro_path is None:
                stream_option: dict[str, str] = {"af": _LOUDNORM_FILTER}
            else:
                filter_parts: list[str] = []
                concat_labels: list[str] = []
                next_input = 1

                if self.intro_path is not None:
                    ffmpeg = ffmpeg.input(str(self.intro_path))
                    filter_parts.append(
                        f"[{next_input}:a]{_STINGER_FORMAT_FILTER},"
                        f"apad=pad_dur={_INTRO_PAUSE_SECONDS}[intro]",
                    )
                    concat_labels.append("[intro]")
                    next_input += 1

                dlg_filters = f"{_LOUDNORM_FILTER},{_STINGER_FORMAT_FILTER}"
                if self.outro_path is not None:
                    dlg_filters = f"{dlg_filters},apad=pad_dur={_OUTRO_PAUSE_SECONDS}"
                filter_parts.append(f"[0:a]{dlg_filters}[dlg]")
                concat_labels.append("[dlg]")

                if self.outro_path is not None:
                    ffmpeg = ffmpeg.input(str(self.outro_path))
                    filter_parts.append(
                        f"[{next_input}:a]{_STINGER_FORMAT_FILTER}[outro]",
                    )
                    concat_labels.append("[outro]")

                concat_inputs = "".join(concat_labels)
                filter_parts.append(
                    f"{concat_inputs}concat=n={len(concat_labels)}:v=0:a=1,"
                    f"{_LOUDNORM_FILTER}[out]",
                )
                ffmpeg = ffmpeg.option("filter_complex", ";".join(filter_parts))
                stream_option = {"map": "[out]"}

            await ffmpeg.output(
                str(output_path),
                {"codec:a": "libmp3lame", "b:a": "128k"},
                write_id3v2=1,
                id3v2_version=3,
                metadata=f"title={title}",
                f="mp3",
                **stream_option,
            ).execute(pcm_bytes)
            duration_seconds = await self._probe_duration_seconds(
                ffprobe_bin=ffprobe_bin,
                mp3_path=output_path,
            )
            return output_path.read_bytes(), duration_seconds

    @staticmethod
    async def _probe_duration_seconds(*, ffprobe_bin: str, mp3_path: Path) -> int:
        """Probe exact encoded MP3 duration in rounded seconds via ffprobe."""
        proc = await asyncio.create_subprocess_exec(
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mp3_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            msg = f"ffprobe failed ({proc.returncode}): {stderr.decode().strip()}"
            raise RuntimeError(msg)
        return round(float(stdout.decode().strip()))
