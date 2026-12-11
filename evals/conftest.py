"""Shared DeepEval fixtures, OpenRouter judges, and Golden dataset loaders."""

import json
import math
import os
import re
from pathlib import Path
from typing import Annotated, Literal

import httpx
import pytest
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import BaseMetric, GEval
from deepeval.metrics.g_eval.utils import Rubric
from deepeval.metrics.jev_eval import JevEval, Noul, Score
from deepeval.models import DeepEvalBaseSystemOneModel, OpenRouterModel
from deepeval.models.system_one.schema import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneAnswers,
    SystemOneQuestion,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams
from pydantic import BaseModel, Field, SecretStr, ValidationError

from evals.golden import CuratorGoldenCase, GoldenCase
from podcast.models import MAX_CONTENT_CHARS, Script, SpeechTurn
from podcast.settings import Settings

_WRITER_GOLDEN_DIR = Path(__file__).parent / "golden" / "writer"
_CURATOR_GOLDEN_DIR = Path(__file__).parent / "golden" / "curator"
_COVER_GOLDEN_DIR = Path(__file__).parent / "golden" / "cover"
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_SYSTEM_ONE_URL = "https://openrouter.ai/api/v1/systemone"
_DEFAULT_JEV_MODEL = "jev-1.14"
_DEFAULT_COVER_JUDGE_MODEL = "google/gemini-3.8-flash"


class _NoulPayload(BaseModel):
    """OpenRouter System One noul probability answer payload."""

    type: Literal["noul"]
    noul: float


class _ChoicePayload(BaseModel):
    """OpenRouter System One categorical choice answer payload."""

    type: Literal["choice"]
    choice: str
    probabilities: dict[str, float]
    confidence: float


class _ScorePayload(BaseModel):
    """OpenRouter System One ordinal score answer payload."""

    type: Literal["score"]
    score: float
    probabilities: dict[int, float]
    confidence: float


type _AnswerPayload = Annotated[
    _NoulPayload | _ChoicePayload | _ScorePayload,
    Field(discriminator="type"),
]


class _UsagePayload(BaseModel):
    """Optional usage/cost block returned by OpenRouter System One."""

    cost: float | None = None


class _SystemOneResponse(BaseModel):
    """Validated JSON response returned by OpenRouter's System One endpoint."""

    answers: dict[str, _AnswerPayload] = Field(default_factory=dict)
    usage: _UsagePayload = Field(default_factory=_UsagePayload)


class OpenRouterJevModel(DeepEvalBaseSystemOneModel):
    """DeepEval System One judge backed by OpenRouter's Jev endpoint."""

    def __init__(
        self,
        api_key: SecretStr,
        model_name: str = _DEFAULT_JEV_MODEL,
    ) -> None:
        """Initialize the OpenRouter Jev adapter."""
        self._api_key = api_key
        self._model_name = model_name
        super().__init__(model=model_name)

    def load_model(self) -> str:
        """Return the configured System One model identifier."""
        return self._model_name

    def get_model_name(self) -> str:
        """Return the configured System One model identifier."""
        return self._model_name

    @staticmethod
    def _serialize_questions(
        questions: dict[str, SystemOneQuestion],
    ) -> dict[str, dict[str, object]]:
        """Translate DeepEval System One questions into OpenRouter API payloads."""
        serialized: dict[str, dict[str, object]] = {}
        for key, question in questions.items():
            if isinstance(question, NoulQuestion):
                entry: dict[str, object] = {
                    "type": "noul",
                    "instructions": question.instructions,
                }
                if question.true is not None or question.false is not None:
                    entry["criteria"] = {
                        "true": question.true,
                        "false": question.false,
                    }
                serialized[key] = entry
            elif isinstance(question, ChoiceQuestion):
                serialized[key] = {
                    "type": "choice",
                    "instructions": question.instructions,
                    "criteria": dict(question.options),
                }
            elif isinstance(question, ScoreQuestion):
                serialized[key] = {
                    "type": "score",
                    "instructions": question.instructions,
                    "criteria": list(question.levels),
                }
            else:
                msg = f"Unsupported System One question type: {type(question)}"
                raise TypeError(msg)
        return serialized

    @staticmethod
    def _parse_response(
        payload: dict[str, object],
    ) -> tuple[SystemOneAnswers, float | None]:
        """Parse OpenRouter System One JSON answers and optional USD cost."""
        parsed = _SystemOneResponse.model_validate(payload)
        answers = SystemOneAnswers()
        for key, item in parsed.answers.items():
            if isinstance(item, _NoulPayload):
                answers.nouls[key] = NoulAnswer(probability=item.noul)
            elif isinstance(item, _ChoicePayload):
                answers.choices[key] = ChoiceAnswer(
                    choice=item.choice,
                    probabilities=item.probabilities,
                    confidence=item.confidence,
                )
            else:
                answers.scores[key] = ScoreAnswer(
                    score=item.score,
                    probabilities=item.probabilities,
                    confidence=item.confidence,
                )
        return answers, parsed.usage.cost

    def _request_payload(
        self,
        state: object,
        questions: dict[str, SystemOneQuestion],
    ) -> tuple[dict[str, str], dict[str, object]]:
        """Build headers and JSON body for OpenRouter System One calls."""
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        body: dict[str, object] = {
            "model": self._model_name,
            "state": state,
            "questions": self._serialize_questions(questions),
        }
        return headers, body

    def decide(
        self,
        state: object,
        questions: dict[str, SystemOneQuestion],
    ) -> tuple[SystemOneAnswers, float | None]:
        """Run a synchronous Jev probability judgement via OpenRouter."""
        headers, body = self._request_payload(state, questions)
        response = httpx.post(_SYSTEM_ONE_URL, headers=headers, json=body, timeout=60.0)
        response.raise_for_status()
        return self._parse_response(response.json())

    async def a_decide(
        self,
        state: object,
        questions: dict[str, SystemOneQuestion],
    ) -> tuple[SystemOneAnswers, float | None]:
        """Run an asynchronous Jev probability judgement via OpenRouter."""
        headers, body = self._request_payload(state, questions)
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(_SYSTEM_ONE_URL, headers=headers, json=body)
            response.raise_for_status()
        return self._parse_response(response.json())


class NDCGAtKMetric(BaseMetric):
    """Deterministic exponential NDCG@k metric comparing ranked story_id lists."""

    def __init__(self, *, k: int = 5, threshold: float = 0.5) -> None:
        """Configure ranking cutoff `k` and passing threshold."""
        self.k = k
        self._threshold = threshold
        self.threshold = threshold
        self.score = 0.0
        self.success = False
        self.reason = ""

    @staticmethod
    def _dcg(relevances: list[int]) -> float:
        """Compute exponential discounted cumulative gain for a relevance sequence."""
        return sum(
            (2**rel - 1) / math.log2(rank + 2)
            for rank, rel in enumerate(relevances)
            if rel > 0
        )

    def measure(self, test_case: LLMTestCase) -> float:
        """Score predicted top-k story_ids against the full expected ranking."""
        expected: list[str] = json.loads(test_case.expected_output or "[]")
        predicted_raw: list[str] = json.loads(test_case.actual_output or "[]")
        predicted = list(dict.fromkeys(predicted_raw))[: self.k]

        if not expected:
            self.score = 0.0
            self.success = False
            self.reason = "Expected ranking is empty."
            return self.score

        grade_for = {
            story_id: len(expected) - idx for idx, story_id in enumerate(expected)
        }
        dcg = self._dcg([grade_for.get(story_id, 0) for story_id in predicted])
        ideal_grades = list(range(len(expected), 0, -1))[: self.k]
        idcg = self._dcg(ideal_grades)
        score = dcg / idcg if idcg > 0 else 0.0
        self.score = score
        self.success = score >= self._threshold
        self.reason = (
            f"NDCG@{self.k}={score:.4f} (threshold={self._threshold}); "
            f"predicted={predicted}, expected={expected}"
        )
        return score

    async def a_measure(self, test_case: LLMTestCase) -> float:
        """Async interface delegating to deterministic synchronous calculation."""
        return self.measure(test_case)

    def is_successful(self) -> bool:
        """Return whether the last measured NDCG@k met the threshold."""
        return bool(self.success)

    @property
    def __name__(self) -> str:  # type: ignore[override]
        """Display name used in DeepEval reports."""
        return f"NDCG@{self.k}"


def serialize_turns(turns: list[SpeechTurn]) -> str:
    """Serialize SpeechTurn items into the canonical JSON payload used by evals."""
    return json.dumps(
        [turn.model_dump(exclude_none=True) for turn in turns],
        ensure_ascii=False,
        indent=2,
    )


def load_golden_dataset() -> EvaluationDataset:
    """Load evals/golden/writer/*.json into a DeepEval EvaluationDataset."""
    goldens: list[Golden] = []
    for path in sorted(_WRITER_GOLDEN_DIR.glob("*.json")):
        case = GoldenCase.model_validate_json(path.read_text(encoding="utf-8"))
        goldens.append(
            Golden(
                name=path.stem,
                input=case.date.isoformat(),
                expected_output=serialize_turns(case.expected_output),
                retrieval_context=[
                    story.content[:MAX_CONTENT_CHARS] for story in case.stories
                ],
                additional_metadata={
                    "stories": [story.model_dump() for story in case.stories],
                },
            ),
        )
    return EvaluationDataset(goldens=goldens)


def load_curator_dataset() -> EvaluationDataset:
    """Load labeled evals/golden/curator/*.json files into an EvaluationDataset."""
    goldens: list[Golden] = []
    for path in sorted(_CURATOR_GOLDEN_DIR.glob("*.json")):
        raw = _LINE_COMMENT_RE.sub("", path.read_text(encoding="utf-8"))
        case = CuratorGoldenCase.model_validate_json(raw)
        if not case.ranking:
            continue
        goldens.append(
            Golden(
                name=path.stem,
                input=case.date.isoformat(),
                expected_output=json.dumps(case.ranking),
            ),
        )
    return EvaluationDataset(goldens=goldens)


def load_cover_dataset() -> EvaluationDataset:
    """Load evals/golden/cover/*.json Script fixtures into an EvaluationDataset."""
    goldens: list[Golden] = []
    for path in sorted(_COVER_GOLDEN_DIR.glob("*.json")):
        script = Script.model_validate_json(path.read_text(encoding="utf-8"))
        goldens.append(
            Golden(
                name=path.stem,
                input=script.published_at.isoformat(),
                additional_metadata={"script": script.model_dump(mode="json")},
            ),
        )
    return EvaluationDataset(goldens=goldens)


@pytest.fixture(scope="session")
def curator_metrics() -> list[BaseMetric]:
    """Provide deterministic NDCG@5 metric for Curator ranking evaluations."""
    return [NDCGAtKMetric(k=5, threshold=0.5)]


_EVAL_API_KEY_FIELDS = {"openrouter_api_key", "exa_api_key"}


@pytest.fixture(scope="session")
def eval_settings() -> Settings:
    """Build Settings with canonical golden voice IDs for scriptwriter evals."""
    try:
        return Settings(
            podcast_owner_email="owner@example.com",
            persona_a_voice_id="persona_a",
            persona_b_voice_id="persona_b",
        )
    except ValidationError as exc:
        errors = exc.errors()
        missing_fields = {
            str(err["loc"][0])
            for err in errors
            if err["type"] == "missing" and err["loc"]
        }
        if (
            len(missing_fields) == len(errors)
            and missing_fields <= _EVAL_API_KEY_FIELDS
        ):
            pytest.skip(
                f"Eval API keys not configured: {', '.join(sorted(missing_fields))}",
            )
        raise


@pytest.fixture(scope="session")
def jev_judge(eval_settings: Settings) -> OpenRouterJevModel:
    """Provide a session-wide OpenRouter-backed Jev System One judge."""
    return OpenRouterJevModel(
        api_key=eval_settings.openrouter_api_key,
        model_name=os.environ.get("JEV_MODEL", _DEFAULT_JEV_MODEL),
    )


def build_script_metrics(jev_judge: OpenRouterJevModel) -> list[BaseMetric]:
    """Build reference-free JevEval metrics for podcast craft and localization."""
    podcast_craft = JevEval(
        name="Podcast Craft & Conversational Dynamics",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        questions=[
            Noul(
                "actual_output reads like a genuinely interactive two-Persona "
                "podcast conversation—with varied turn lengths, crisp short "
                "reactions, playful pushback, genuine follow-up questions, and "
                "callbacks to what the other Persona just said—rather than two "
                "Personas merely taking turns reciting sequential summary "
                "paragraphs, essay prose, or AI-generated filler.",
            ),
            Noul(
                "actual_output opens like a produced podcast Episode—hooking "
                "the listener directly into the lead Story without recited "
                "job titles, bios, or forced name-roll intros—then connects "
                "stories via clean thematic pivots (rather than mechanical "
                "signposting like 'moving on to topic two' or 'in conclusion') "
                "and lands on a natural close.",
            ),
            Noul(
                "actual_output reads as crisp, natural spoken dialogue free of "
                "repetitive AI writing crutches—such as repeated negation-then-"
                "reveal binary contrasts ('not X, it's Y' or its equivalent in "
                "the Episode's language), colon-reveal setups, human-body "
                "clichés (drinking coffee, commuting), or forced comedy detours.",
            ),
            Noul(
                "The turn-level vocal delivery `instructions` in actual_output "
                "give specific, varied, moment-level audio direction (such as "
                "laughs, pauses, emphasis on key words, or emotional shifts, "
                "with neutral lines omitted), rather than missing, generic, or "
                "boilerplate tone labels repeated across turns (like "
                "'informative and professional tone' or 'enthusiastic tone').",
            ),
            Score(
                "Regardless of language or topic, how authentically does "
                "actual_output read as a broadcast-ready, conversational "
                "podcast Script?",
                levels=[
                    "Robotic, stiff, or unmistakably AI-generated summary",
                    "Informative alternating summaries, noticeably scripted or flat",
                    "Natural, engaging two-Persona conversation with solid flow",
                    "Broadcast-ready podcast craft with vivid chemistry and delivery",
                ],
            ),
        ],
        system_one_model=jev_judge,
        threshold=0.75,
    )
    editorial_polish = JevEval(
        name="Editorial Polish & Localization",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        questions=[
            Noul(
                "actual_output reads as an original, standalone editorial "
                "podcast with zero meta-references to online aggregator "
                "threads, comment sections, or forums (such as 'na thread', "
                "'in the thread', 'nos comentários', or 'on Hacker News').",
            ),
            Noul(
                "Whenever actual_output mentions countries, elections, laws, "
                "regulators, or institutions outside the locale of its spoken "
                "language, it identifies their country or context clearly for "
                "local listeners instead of assuming foreign context "
                "implicitly (for example, saying 'nos Estados Unidos' or "
                "'eleições americanas' in Portuguese rather than bare "
                "'as eleições').",
            ),
            Noul(
                "actual_output uses natural, idiomatic spoken phrasing native "
                "to its language, free of stiff word-for-word translations, "
                "awkward foreign-language calques, or over-translated English "
                "tech jargon (keeping established English engineering/AI terms "
                "like 'stack', 'Mixture of Experts', or 'self-hosted' natural "
                "in English rather than literal calques like 'pilha', 'mistura "
                "de especialistas', or 'auto-hospedado').",
            ),
        ],
        system_one_model=jev_judge,
        threshold=0.75,
    )
    return [podcast_craft, editorial_polish]


@pytest.fixture(scope="session")
def script_metrics(jev_judge: OpenRouterJevModel) -> list[BaseMetric]:
    """Provide reusable DeepEval JevEval podcast-craft metrics."""
    return build_script_metrics(jev_judge)


@pytest.fixture(scope="session")
def cover_judge(eval_settings: Settings) -> OpenRouterModel:
    """Provide a session-wide OpenRouter vision-capable judge for cover evals."""
    return OpenRouterModel(
        model=os.environ.get("COVER_JUDGE_MODEL", _DEFAULT_COVER_JUDGE_MODEL),
        api_key=eval_settings.openrouter_api_key.get_secret_value(),
        temperature=0.0,
    )


def build_cover_metrics(cover_judge: OpenRouterModel) -> list[BaseMetric]:
    """Build multimodal GEval metrics for textless Episode cover art quality."""
    textless_focus = GEval(
        name="Textless Single-Subject Focus",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            (
                "Inspect the entire generated cover in actual_output and verify it "
                "is purely visual, containing zero embedded words, letters, "
                "numbers, watermarks, mastheads, or typography anywhere in the "
                "frame so it works unchanged in any language."
            ),
            (
                "Confirm the composition centers on one single, bold conceptual "
                "visual subject rather than a multi-panel collage or competing "
                "secondary scenes."
            ),
            (
                "Verify that the single conceptual subject clearly represents the "
                "lead Story described in input rather than secondary topics."
            ),
        ],
        rubric=[
            Rubric(
                score_range=(0, 3),
                expected_outcome=(
                    "Contains visible text, letters, numbers, or a masthead, or "
                    "depicts an unrelated or cluttered multi-story collage."
                ),
            ),
            Rubric(
                score_range=(4, 6),
                expected_outcome=(
                    "Mostly visual with minor stray glyphs or pseudo-text artifacts, "
                    "or a loosely connected composition with competing visual "
                    "elements."
                ),
            ),
            Rubric(
                score_range=(7, 8),
                expected_outcome=(
                    "Completely textless artwork centered on a single conceptual "
                    "subject clearly tied to the lead Story, with minor visual "
                    "distractions."
                ),
            ),
            Rubric(
                score_range=(9, 10),
                expected_outcome=(
                    "Purely visual, 100% textless editorial cover with one iconic, "
                    "unmistakable conceptual subject directly representing the "
                    "lead Story."
                ),
            ),
        ],
        model=cover_judge,
        threshold=0.7,
    )
    thumbnail_legibility = GEval(
        name="50x50px Thumbnail Legibility",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            (
                "Inspect the generated cover in actual_output and evaluate how "
                "clearly its silhouette and focal concept read when scaled down "
                "to a 50x50px mobile podcast thumbnail."
            ),
            (
                "Confirm the composition centers on one bold, high-contrast "
                "minimalist geometric illustration with clean shapes and "
                "uncluttered negative space."
            ),
            (
                "Confirm strong figure-ground contrast between the emerald green, "
                "coral-red, and off-white foreground elements and the dark "
                "#0D1117 charcoal background."
            ),
            (
                "Verify the continuous #0D1117 dark charcoal background extends "
                "full-bleed to all four outer edges (completely free of outer "
                "borders, frames, or whitespace) with open dark space around the "
                "centered focal subject so circular or rounded-corner app masks "
                "leave every critical detail intact."
            ),
        ],
        rubric=[
            Rubric(
                score_range=(0, 3),
                expected_outcome=(
                    "Crowded composition, fine or muddy detail, weak contrast, an "
                    "outer white/light border or frame, or key artwork extending "
                    "into the outer edges where a 50x50px app mask clips it."
                ),
            ),
            Rubric(
                score_range=(4, 6),
                expected_outcome=(
                    "Recognizable focal artwork at full size, while intricate "
                    "details, cramped outer edges, or visual busyness weaken "
                    "clarity at 50x50px."
                ),
            ),
            Rubric(
                score_range=(7, 8),
                expected_outcome=(
                    "Clear single focal illustration with strong contrast on a "
                    "full-bleed dark canvas and open dark space around the "
                    "centered subject that remains readable at 50x50px."
                ),
            ),
            Rubric(
                score_range=(9, 10),
                expected_outcome=(
                    "Instantly recognizable at 50x50px: bold minimalist focal "
                    "silhouette, vivid contrast against a full-bleed dark canvas, "
                    "and uncluttered open dark space around the centered subject."
                ),
            ),
        ],
        model=cover_judge,
        threshold=0.7,
    )
    visual_consistency = GEval(
        name="Master Cover Visual Consistency",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.CONTEXT],
        evaluation_steps=[
            (
                "Compare the generated Episode cover in actual_output side by side "
                "with the master reference cover in context."
            ),
            (
                "Verify the background matches the master cover's dark-mode "
                "matte charcoal canvas (#0D1117) with subtle grain texture."
            ),
            (
                "Verify the focal illustration inherits the master cover's "
                "editorial color palette (emerald/forest green, coral-red/crimson, "
                "and crisp off-white highlights) and clean minimalist geometric "
                "editorial mood."
            ),
            (
                "Confirm the Episode cover adapts the master cover's palette and "
                "visual identity into a purely visual, textless composition that "
                "reads as part of the same unified publication."
            ),
        ],
        rubric=[
            Rubric(
                score_range=(0, 3),
                expected_outcome=(
                    "Diverges substantially from the master cover's dark charcoal "
                    "ground, emerald and coral-red palette, or minimalist "
                    "editorial style."
                ),
            ),
            Rubric(
                score_range=(4, 6),
                expected_outcome=(
                    "Echoes the dark background or accent colors partially, while "
                    "the palette, lighting, or illustrative style drifts "
                    "noticeably from the master cover."
                ),
            ),
            Rubric(
                score_range=(7, 8),
                expected_outcome=(
                    "Clearly belongs to the same publication as the master cover: "
                    "consistent dark charcoal canvas, matching emerald green, "
                    "coral-red, and off-white accents, and cohesive minimalist "
                    "editorial feel with minor stylistic variance."
                ),
            ),
            Rubric(
                score_range=(9, 10),
                expected_outcome=(
                    "Seamless visual sibling to the master cover across dark "
                    "matte charcoal ground, emerald and coral-red accent palette, "
                    "subtle grain texture, and minimalist geometric editorial "
                    "aesthetic without repeating the master cover's text."
                ),
            ),
        ],
        model=cover_judge,
        threshold=0.7,
    )
    editorial_craft = GEval(
        name="Editorial Craft & Visual Polish",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            (
                "Inspect actual_output as a published minimalist editorial cover "
                "in the spirit of The Economist, Wired, or The New Yorker."
            ),
            (
                "Verify cohesive graphic design: balanced proportions, crisp "
                "edge craft, subtle print depth or grain, and purposeful "
                "negative space."
            ),
            (
                "Confirm the visual concept expresses a clear, tasteful "
                "editorial metaphor grounded in the lead Story from input."
            ),
        ],
        rubric=[
            Rubric(
                score_range=(0, 3),
                expected_outcome=(
                    "Amateurish clipart, PowerPoint-grade arrows or bars, "
                    "awkwardly pasted shapes, malformed geometry, or a cheap "
                    "literal icon."
                ),
            ),
            Rubric(
                score_range=(4, 5),
                expected_outcome=(
                    "Clean shapes with generic stock-icon execution, stiff "
                    "composition, or a flat slide-diagram feel lacking "
                    "editorial polish."
                ),
            ),
            Rubric(
                score_range=(6, 8),
                expected_outcome=(
                    "Polished, cohesive minimalist editorial illustration with "
                    "clean geometry, balanced proportions, and a clear, tasteful "
                    "conceptual metaphor."
                ),
            ),
            Rubric(
                score_range=(9, 10),
                expected_outcome=(
                    "Publication-grade minimalist editorial cover with striking "
                    "conceptual wit, refined visual balance, and crisp craft."
                ),
            ),
        ],
        model=cover_judge,
        threshold=0.6,
    )
    return [
        textless_focus,
        thumbnail_legibility,
        visual_consistency,
        editorial_craft,
    ]


@pytest.fixture(scope="session")
def cover_metrics(cover_judge: OpenRouterModel) -> list[BaseMetric]:
    """Provide multimodal DeepEval GEval metrics for Episode cover art."""
    return build_cover_metrics(cover_judge)
