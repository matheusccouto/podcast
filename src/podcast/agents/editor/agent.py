"""Surgical Script Editor subagent applying editorial feedback to a Dialogue."""

from dataclasses import dataclass
from importlib import resources

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelRequest, after_agent, dynamic_prompt
from langchain.agents.structured_output import ToolStrategy
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from podcast.agents.model import chat_model
from podcast.models import (
    Dialogue,
    Persona,
    validate_persona_voices,
)

_SYSTEM_TEMPLATE = PromptTemplate.from_template(
    resources.files(__package__).joinpath("instructions.md").read_text("utf-8"),
    template_format="jinja2",
)
_USER_TEMPLATE = PromptTemplate.from_template(
    resources.files(__package__).joinpath("prompt.md").read_text("utf-8"),
    template_format="jinja2",
)


@dataclass(frozen=True, slots=True)
class EditorContext:
    """Per-invocation runtime context injected into the Surgical Script Editor."""

    personas: tuple[Persona, Persona]
    language: str = "pt-BR"

    def __post_init__(self) -> None:
        """Require distinct, non-empty voice_id values for both Personas."""
        validate_persona_voices(self.personas)


def format_editor_prompt(dialogue: Dialogue, feedback: str) -> str:
    """Render the Surgical Script Editor prompt from draft Dialogue and feedback."""
    return _USER_TEMPLATE.format(
        dialogue_json=dialogue.model_dump_json(indent=2),
        feedback=feedback,
    )


@dynamic_prompt
def _editor_prompt(request: ModelRequest[EditorContext]) -> str:
    """Render surgical editing instructions for the configured Personas and language."""
    ctx = request.runtime.context
    return _SYSTEM_TEMPLATE.format(
        language=ctx.language,
        personas=ctx.personas,
    )


@after_agent
def _validate_voices(
    state: AgentState[Dialogue],
    runtime: Runtime[EditorContext],
) -> None:
    """Verify edited Dialogue turns match configured Persona voice_ids."""
    dialogue = state.get("structured_response")
    if dialogue is not None:
        dialogue.checked_turns(runtime.context.personas)


script_editor = create_agent(
    model=chat_model,
    tools=[],
    middleware=[_editor_prompt, _validate_voices],
    context_schema=EditorContext,
    response_format=ToolStrategy(Dialogue),
    name="script_editor",
)
