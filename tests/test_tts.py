"""Tests for SpeechTurn validation and OpenRouterTTS encoding."""

import json
import math
import re
import shutil
import struct
import subprocess

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from podcast.models import SpeechTurn, SynthesizedAudio
from podcast.settings import Settings
from podcast.tts import OpenRouterTTS

_SAMPLE_VOICES = ("Puck", "Aoede")
_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _generate_sine_pcm(
    *,
    seconds: int,
    amplitude: int,
    sample_rate: int = 24_000,
) -> bytes:
    """Generate mono 440Hz s16le PCM audio at a given duration and amplitude."""
    total_samples = seconds * sample_rate
    samples = [
        round(amplitude * math.sin(2 * math.pi * 440 * i / sample_rate))
        for i in range(total_samples)
    ]
    return struct.pack(f"<{total_samples}h", *samples)


def _probe_mp3(mp3_bytes: bytes) -> dict[str, object]:
    """Inspect encoded MP3 streams and container metadata with ffprobe."""
    ffprobe_bin = shutil.which("ffprobe")
    assert ffprobe_bin is not None
    result = subprocess.run(  # noqa: S603
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            "pipe:0",
        ],
        input=mp3_bytes,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def _measure_loudness(mp3_bytes: bytes) -> tuple[float, float]:
    """Measure integrated loudness (LUFS) and true peak (dBTP) via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    result = subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-i",
            "pipe:0",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        input=mp3_bytes,
        capture_output=True,
        check=True,
    )
    match = _LOUDNORM_JSON_RE.search(result.stderr.decode())
    assert match is not None
    stats = json.loads(match.group(0))
    return float(stats["input_i"]), float(stats["input_tp"])


@pytest.fixture(scope="module")
def sine_pcm_one_second() -> bytes:
    """Generate 1 second of 440Hz mono s16le PCM audio for offline ffmpeg checks."""
    return _generate_sine_pcm(seconds=1, amplitude=8_000)


@pytest.fixture
def live_turns(
    live_settings: Settings,
    sample_turns: list[SpeechTurn],
) -> list[SpeechTurn]:
    """Bind configured or fallback OpenRouter TTS voice IDs onto sample_turns."""
    voices = (
        live_settings.persona_a_voice_id or _SAMPLE_VOICES[0],
        live_settings.persona_b_voice_id or _SAMPLE_VOICES[1],
    )
    return [
        turn.model_copy(update={"voice": voice})
        for turn, voice in zip(sample_turns, voices, strict=True)
    ]


def test_speech_turn_accepts_verbatim_text_and_instructions() -> None:
    """SpeechTurn accepts clean spoken text with model-agnostic delivery direction."""
    valid = SpeechTurn(
        voice="Puck",
        text="Agora vamos entender como o kernel processa isso.",
        instructions="Amused, brief chuckle at the start",
    )
    assert valid.voice == "Puck"
    assert valid.instructions == "Amused, brief chuckle at the start"


@pytest.mark.parametrize(
    "bad_text",
    [
        "Sim.",
        "<speak>Ola mundo em XML.</speak>",
        "Isso foi muito rapido (laughs) no servidor.",
        "[chuckle] Agora vamos entender como o kernel processa isso.",
        "[unbalanced bracket inside spoken sentence here.",
    ],
)
def test_speech_turn_rejects_inline_markup_and_short_turns(bad_text: str) -> None:
    """SpeechTurn rejects short utterances, XML, stage parens, and inline brackets."""
    with pytest.raises(ValidationError):
        SpeechTurn(voice="Puck", text=bad_text)


async def test_synthesize_encodes_pcm_to_mp3_via_ffmpeg(
    sample_turns: list[SpeechTurn],
    sine_pcm_one_second: bytes,
) -> None:
    """Multi-turn batch PCM bytes are normalized into MP3 via ffmpeg."""
    captured_payloads: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        """Capture outgoing multi-turn TTS payload and return synthetic 1s PCM bytes."""
        captured_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=sine_pcm_one_second,
            headers={"content-type": "audio/pcm; rate=24000; channels=1"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        tts = OpenRouterTTS(
            api_key=SecretStr("unused"),
            client=client,
        )
        audio = await tts.synthesize(sample_turns, title="Teste de Sintese")

    assert captured_payloads == [
        {
            "model": "google/gemini-3.8-flash-tts",
            "input": [
                {
                    "text": turn.text,
                    "voice": turn.voice,
                    "instructions": turn.instructions,
                }
                for turn in sample_turns
            ],
            "response_format": "pcm",
        },
    ]
    assert audio.mp3_bytes[:3] == b"ID3"
    assert audio.duration_seconds == 1
    probe = _probe_mp3(audio.mp3_bytes)
    assert isinstance(probe["format"], dict)
    assert probe["format"]["format_name"] == "mp3"
    assert probe["format"]["tags"]["title"] == "Teste de Sintese"


@pytest.mark.parametrize("amplitude", [2_000, 16_000])
async def test_synthesize_normalizes_loudness_to_minus_16_lufs(
    sample_turns: list[SpeechTurn],
    amplitude: int,
) -> None:
    """Quiet and loud PCM inputs both normalize near -16 LUFS with safe true peak."""
    pcm_bytes = _generate_sine_pcm(seconds=3, amplitude=amplitude)
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            content=pcm_bytes,
            headers={"content-type": "audio/pcm; rate=24000; channels=1"},
        ),
    )

    async with httpx.AsyncClient(transport=transport) as client:
        tts = OpenRouterTTS(api_key=SecretStr("unused"), client=client)
        audio = await tts.synthesize(sample_turns, title="Loudness Check")

    integrated_lufs, true_peak_dbtp = _measure_loudness(audio.mp3_bytes)
    assert -17.5 <= integrated_lufs <= -14.5
    assert true_peak_dbtp <= -1.5


async def test_synthesize_splits_batches_and_forwards_instructions(
    sine_pcm_one_second: bytes,
) -> None:
    """Long dialogues split on turn boundaries and include per-turn instructions."""
    turns = [
        SpeechTurn(
            voice="v1",
            text="Primeiro turno bem longo para forcar divisao em dois lotes.",
            instructions="Speak warmly in pt-BR.",
        ),
        SpeechTurn(
            voice="v2",
            text="Segundo turno tambem longo para ir no segundo lote de audio.",
        ),
    ]
    captured_payloads: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=sine_pcm_one_second,
            headers={"content-type": "audio/pcm; rate=24000; channels=1"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        tts = OpenRouterTTS(
            api_key=SecretStr("unused"),
            max_batch_chars=90,
            client=client,
        )
        audio = await tts.synthesize(turns, title="Teste Lotes")

    assert captured_payloads == [
        {
            "model": "google/gemini-3.8-flash-tts",
            "input": [
                {
                    "text": turns[0].text,
                    "voice": "v1",
                    "instructions": "Speak warmly in pt-BR.",
                },
            ],
            "response_format": "pcm",
        },
        {
            "model": "google/gemini-3.8-flash-tts",
            "input": [{"text": turns[1].text, "voice": "v2"}],
            "response_format": "pcm",
        },
    ]
    assert audio.duration_seconds == 2


async def test_synthesize_refuses_to_guess_missing_pcm_header_params(
    sample_turns: list[SpeechTurn],
) -> None:
    """Missing rate or channels in PCM Content-Type raises ValueError loudly."""
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            content=b"\x00\x00",
            headers={"content-type": "audio/pcm"},
        ),
    )
    async with httpx.AsyncClient(transport=transport) as client:
        tts = OpenRouterTTS(api_key=SecretStr("unused"), client=client)
        with pytest.raises(ValueError, match="rate or channels"):
            await tts.synthesize(sample_turns, title="Missing PCM Header")


async def test_synthesize_rejects_empty_pcm_audio(
    sample_turns: list[SpeechTurn],
) -> None:
    """Empty PCM response raises ValueError loudly instead of writing a 0s MP3."""
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            content=b"",
            headers={"content-type": "audio/pcm; rate=24000; channels=1"},
        ),
    )
    async with httpx.AsyncClient(transport=transport) as client:
        tts = OpenRouterTTS(api_key=SecretStr("unused"), client=client)
        with pytest.raises(ValueError, match="empty PCM"):
            await tts.synthesize(sample_turns, title="Empty PCM")


@pytest.mark.live
async def test_synthesize_live_audio_and_encode_mp3(
    live_settings: Settings,
    live_turns: list[SpeechTurn],
) -> None:
    """Live TTS synthesis returns valid normalized MP3 audio."""
    tts = OpenRouterTTS(
        api_key=live_settings.openrouter_api_key,
        model=live_settings.tts_model,
    )

    audio = await tts.synthesize(live_turns, title="Teste Ao Vivo")

    assert isinstance(audio, SynthesizedAudio)
    assert len(audio.mp3_bytes) > 1000
    assert audio.mp3_bytes[:3] == b"ID3"
    assert audio.duration_seconds >= 1
