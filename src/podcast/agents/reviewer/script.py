"""Script Reviewer subagent evaluating draft Dialogue quality."""

from dataclasses import dataclass
from importlib import resources

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.agents.structured_output import ToolStrategy
from langchain_core.prompts import PromptTemplate

from podcast.agents.model import chat_model
from podcast.models import (
    Dialogue,
    Persona,
    ScriptReview,
    validate_persona_voices,
)

_SYSTEM_TEMPLATE = PromptTemplate.from_template(
    resources.files(__package__).joinpath("script.md").read_text("utf-8"),
    template_format="jinja2",
)


@dataclass(frozen=True, slots=True)
class ScriptReviewContext:
    """Per-invocation runtime context injected into the Script Reviewer."""

    personas: tuple[Persona, Persona]
    language: str = "pt-BR"

    def __post_init__(self) -> None:
        """Require distinct, non-empty voice_id values for both Personas."""
        validate_persona_voices(self.personas)


def format_review_prompt(dialogue: Dialogue) -> str:
    """Serialize a draft Dialogue as JSON for editorial review."""
    return dialogue.model_dump_json(indent=2)


@dynamic_prompt
def _reviewer_prompt(request: ModelRequest[ScriptReviewContext]) -> str:
    """Render review rubric instructions for the configured Personas and language."""
    ctx = request.runtime.context
    return _SYSTEM_TEMPLATE.format(
        language=ctx.language,
        personas=ctx.personas,
    )


script_reviewer = create_agent(
    model=chat_model,
    tools=[],
    middleware=[_reviewer_prompt],
    context_schema=ScriptReviewContext,
    response_format=ToolStrategy(ScriptReview),
    name="script_reviewer",
)
