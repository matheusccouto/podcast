"""Tests for single-shot per-Episode cover generation via OpenRouter."""

import base64
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import httpx
import pytest
from deepeval.metrics import GEval
from deepeval.models import OpenRouterModel
from ffmpeg.asyncio import FFmpeg
from pydantic import SecretStr

from evals.conftest import build_cover_metrics, load_cover_dataset
from podcast.cover import (
    COVER_SIZE,
    DEFAULT_COVER_MODEL,
    DEFAULT_REFERENCE_COVER,
    OpenRouterCoverGenerator,
    format_cover_prompt,
)
from podcast.models import Script, Segment, SpeechTurn
from podcast.settings import Settings

_NEGATION_RE = re.compile(
    r"\b(?:don't|do not|never|avoid|no microphones|no headphones)\b",
    re.IGNORECASE,
)


async def _generate_test_png(*, width: int = 512, height: int = 384) -> bytes:
    """Create a synthetic raster PNG via ffmpeg for offline cover tests."""
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    return await (
        FFmpeg(executable=ffmpeg_bin)
        .option("y")
        .input(f"color=c=#112233:s={width}x{height}", f="lavfi")
        .output("pipe:1", vframes=1, f="image2pipe", vcodec="png")
        .execute()
    )


def _probe_image(image_bytes: bytes) -> dict[str, object]:
    """Inspect encoded image stream metadata with ffprobe."""
    ffprobe_bin = shutil.which("ffprobe")
    assert ffprobe_bin is not None
    result = subprocess.run(  # noqa: S603
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            "pipe:0",
        ],
        input=image_bytes,
        capture_output=True,
        check=True,
    )
    streams = json.loads(result.stdout)["streams"]
    assert streams
    return streams[0]


@pytest.fixture
def sample_script(sample_turns: list[SpeechTurn]) -> Script:
    """Provide a minimal valid Script with a lead Story Segment."""
    return Script(
        published_at=date(2026, 11, 20),
        title="Ring Buffers no Kernel",
        summary="Como io_uring e ring buffers sem copia cortam latencia de cauda.",
        language="pt-BR",
        segments=[
            Segment(
                story_id="9002",
                title="Zero-Copy Ring Buffers in Rust Async Kernels",
                url="https://example.com/rust-ringbuf",
                key_facts=[
                    "Latencia de cauda caiu 42% em proxies de alta carga.",
                    "Elimina alocacoes por pacote no caminho critico.",
                ],
            ),
        ],
        turns=sample_turns,
    )


def test_format_cover_prompt_uses_lead_story_and_positive_framing(
    sample_script: Script,
) -> None:
    """Cover prompt is textless, language-agnostic, and uses positive framing."""
    prompt = format_cover_prompt(sample_script)

    assert "pt-BR" not in prompt
    assert "textless" in prompt.lower()
    assert "full-bleed" in prompt.lower()
    assert "edge-to-edge" in prompt.lower()
    assert "#0D1117" in prompt
    assert sample_script.title in prompt
    assert sample_script.segments[0].title in prompt
    assert sample_script.summary in prompt
    assert "Latencia de cauda caiu 42%" in prompt
    assert _NEGATION_RE.search(prompt) is None


async def test_generate_sends_openrouter_request_and_normalizes_1400x1400_jpeg(
    sample_script: Script,
    tmp_path: Path,
) -> None:
    """Generator sends one /images call and normalizes output to 1400x1400 JPEG."""
    ref_cover = tmp_path / "cover.jpg"
    ref_bytes = b"\xff\xd8\xffref-master-cover"
    ref_cover.write_bytes(ref_bytes)
    synthetic_png = await _generate_test_png(width=512, height=384)

    captured_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "created": 1791300825,
                "data": [
                    {
                        "b64_json": base64.b64encode(synthetic_png).decode("ascii"),
                        "media_type": "image/png",
                    },
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        generator = OpenRouterCoverGenerator(
            api_key=SecretStr("secret-openrouter-key"),
            reference_cover_path=ref_cover,
            client=client,
        )
        jpeg_bytes = await generator.generate(sample_script)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.method == "POST"
    assert str(req.url) == "https://openrouter.ai/api/v1/images"
    assert req.headers["authorization"] == "Bearer secret-openrouter-key"

    payload = json.loads(req.content)
    expected_ref = "data:image/jpeg;base64," + base64.b64encode(ref_bytes).decode(
        "ascii"
    )
    assert payload == {
        "model": DEFAULT_COVER_MODEL,
        "prompt": format_cover_prompt(sample_script),
        "input_references": [
            {
                "type": "image_url",
                "image_url": {"url": expected_ref},
            },
        ],
        "aspect_ratio": "1:1",
        "resolution": "1K",
        "n": 1,
    }

    assert jpeg_bytes[:3] == b"\xff\xd8\xff"
    stream = _probe_image(jpeg_bytes)
    assert stream["codec_name"] == "mjpeg"
    assert stream["width"] == COVER_SIZE
    assert stream["height"] == COVER_SIZE


async def test_generate_downloads_signed_url_when_b64_json_is_absent(
    sample_script: Script,
    tmp_path: Path,
) -> None:
    """Generator downloads signed image URL (following redirects) when b64 is absent."""
    ref_cover = tmp_path / "cover.jpg"
    ref_cover.write_bytes(b"\xff\xd8\xffref")
    synthetic_png = await _generate_test_png(width=256, height=256)
    signed_url = "https://storage.example.com/generated/cover.png"
    cdn_url = "https://cdn.example.com/assets/cover.png"

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"data": [{"url": signed_url}]})
        if str(request.url) == signed_url:
            return httpx.Response(302, headers={"Location": cdn_url})
        assert str(request.url) == cdn_url
        return httpx.Response(200, content=synthetic_png)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        generator = OpenRouterCoverGenerator(
            api_key=SecretStr("test-key"),
            reference_cover_path=ref_cover,
            client=client,
        )
        jpeg_bytes = await generator.generate(sample_script)

    stream = _probe_image(jpeg_bytes)
    assert stream["codec_name"] == "mjpeg"
    assert stream["width"] == COVER_SIZE
    assert stream["height"] == COVER_SIZE


async def test_generate_fails_loudly_on_http_error_without_retries(
    sample_script: Script,
    tmp_path: Path,
) -> None:
    """HTTP errors raise httpx.HTTPStatusError immediately with zero retry loops."""
    ref_cover = tmp_path / "cover.jpg"
    ref_cover.write_bytes(b"\xff\xd8\xffref")
    call_count = 0

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(502, json={"error": "upstream failure"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        generator = OpenRouterCoverGenerator(
            api_key=SecretStr("test-key"),
            reference_cover_path=ref_cover,
            client=client,
        )
        with pytest.raises(httpx.HTTPStatusError):
            await generator.generate(sample_script)

    assert call_count == 1


@pytest.mark.parametrize(
    "bad_body",
    [
        {},
        {"data": []},
        {"data": [{}]},
        {"data": [{"b64_json": "!!!not-valid-base64!!!"}]},
    ],
)
async def test_generate_fails_loudly_on_empty_or_malformed_response(
    sample_script: Script,
    tmp_path: Path,
    bad_body: dict[str, object],
) -> None:
    """Malformed or empty OpenRouter image payloads raise ValueError loudly."""
    ref_cover = tmp_path / "cover.jpg"
    ref_cover.write_bytes(b"\xff\xd8\xffref")
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=bad_body))

    async with httpx.AsyncClient(transport=transport) as client:
        generator = OpenRouterCoverGenerator(
            api_key=SecretStr("test-key"),
            reference_cover_path=ref_cover,
            client=client,
        )
        with pytest.raises(ValueError, match=r"OpenRouter|base64"):
            await generator.generate(sample_script)


async def test_generate_fails_loudly_when_reference_cover_is_missing(
    sample_script: Script,
    tmp_path: Path,
) -> None:
    """Missing master cover raises FileNotFoundError before calling OpenRouter."""
    called = False

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"data": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        generator = OpenRouterCoverGenerator(
            api_key=SecretStr("test-key"),
            reference_cover_path=tmp_path / "missing-cover.jpg",
            client=client,
        )
        with pytest.raises(FileNotFoundError):
            await generator.generate(sample_script)

    assert called is False


def test_default_reference_cover_resolves_outside_repo_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Default master cover path resolves regardless of current working directory."""
    monkeypatch.chdir(tmp_path)
    assert DEFAULT_REFERENCE_COVER.is_absolute()
    assert DEFAULT_REFERENCE_COVER.name == "cover.jpg"
    assert DEFAULT_REFERENCE_COVER.is_file()


def test_load_cover_dataset_validates_golden_scripts() -> None:
    """Cover golden dataset loads valid pt-BR Script fixtures."""
    dataset = load_cover_dataset()

    assert len(dataset.goldens) >= 3
    for golden in dataset.goldens:
        assert golden.name
        assert golden.additional_metadata is not None
        script = Script.model_validate(golden.additional_metadata["script"])
        assert script.language == "pt-BR"
        assert script.segments


def test_build_cover_metrics_uses_positive_framing_and_mece_rubrics() -> None:
    """Cover GEval metrics define positive-framed steps and MECE 0-10 rubrics."""
    assert Settings.model_fields["cover_model"].default == DEFAULT_COVER_MODEL
    judge = OpenRouterModel(model="google/gemini-3.8-flash", api_key="test-key")
    metrics = build_cover_metrics(judge)

    assert [metric.__name__ for metric in metrics] == [
        "Textless Single-Subject Focus [GEval]",
        "50x50px Thumbnail Legibility [GEval]",
        "Master Cover Visual Consistency [GEval]",
        "Editorial Craft & Visual Polish [GEval]",
    ]
    for metric in metrics:
        assert isinstance(metric, GEval)
        assert metric.evaluation_steps
        assert metric.rubric
        assert metric.threshold == metric.rubric[2].score_range[0] / 10
        covered: list[int] = []
        for band in metric.rubric:
            start, end = band.score_range
            covered.extend(range(start, end + 1))
            assert _NEGATION_RE.search(band.expected_outcome) is None
            assert "+ DAILY" not in band.expected_outcome
            assert "EM PORTUGUÊS" not in band.expected_outcome
        assert covered == list(range(11))
        for step in metric.evaluation_steps:
            assert _NEGATION_RE.search(step) is None
            assert "+ DAILY" not in step
            assert "EM PORTUGUÊS" not in step
