"""Multimodal DeepEval evaluations for per-Episode AI cover art."""

import asyncio
import base64
from typing import cast

import pytest
from deepeval import assert_test
from deepeval.dataset import Golden
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase, MLLMImage

from evals.conftest import load_cover_dataset
from podcast.cover import (
    DEFAULT_REFERENCE_COVER,
    OpenRouterCoverGenerator,
    format_cover_prompt,
)
from podcast.models import Script
from podcast.settings import Settings

_COVER_DATASET = load_cover_dataset()
if not _COVER_DATASET.goldens:
    pytest.skip(
        "No Script fixtures in evals/golden/cover/.",
        allow_module_level=True,
    )


@pytest.mark.parametrize(
    "golden",
    _COVER_DATASET.goldens,
    ids=lambda golden: golden.name or "golden",
)
def test_cover_matches_editorial_quality_bar(
    golden: Golden,
    eval_settings: Settings,
    cover_metrics: list[BaseMetric],
) -> None:
    """Evaluate generated Episode cover textless focus, legibility, and consistency."""
    metadata = cast("dict[str, object]", golden.additional_metadata or {})
    script = Script.model_validate(metadata["script"])

    generator = OpenRouterCoverGenerator(
        api_key=eval_settings.openrouter_api_key,
        model=eval_settings.cover_model,
    )
    cover_bytes = asyncio.run(generator.generate(script))

    generated_image = MLLMImage(
        dataBase64=base64.b64encode(cover_bytes).decode("ascii"),
        mimeType="image/jpeg",
    )
    reference_image = MLLMImage(url=str(DEFAULT_REFERENCE_COVER))

    test_case = LLMTestCase(
        name=golden.name,
        input=format_cover_prompt(script),
        actual_output=f"{generated_image}",
        context=[f"Master reference cover:\n{reference_image}"],
    )
    assert_test(test_case, cover_metrics)
