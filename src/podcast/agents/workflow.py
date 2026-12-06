"""Editorial workflow connecting Curator, Writer, Script Reviewer, and Script Editor."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import httpx
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, SecretStr

from podcast.agents.curator import Curator
from podcast.agents.editor import EditorContext, format_editor_prompt, script_editor
from podcast.agents.reviewer import (
    ScriptReviewContext,
    format_review_prompt,
    script_reviewer,
)
from podcast.agents.writer import WriterContext, format_writer_prompt, writer
from podcast.fetcher import ContentFetcher
from podcast.models import (
    CuratedStory,
    Dialogue,
    Episode,
    Persona,
    Script,
    ScriptReview,
    Segment,
)
from podcast.sources import Source

logger = logging.getLogger(__name__)

MAX_SCRIPT_REVISIONS = 2


@dataclass(frozen=True, slots=True)
class PodcastContext:
    """Per-invocation runtime dependencies for the editorial workflow."""

    personas: tuple[Persona, Persona]
    openrouter_api_key: SecretStr
    source: Source
    fetcher: ContentFetcher
    curator_model: str = "jev-1.14"
    language: str = "pt-BR"
    recent_episodes: Sequence[Episode] = ()
    client: httpx.AsyncClient | None = None


class PodcastState(BaseModel):
    """Shared LangGraph workflow state flowing through curation, writing, and review."""

    episode_date: date
    segments: list[Segment] = Field(default_factory=list)
    curated_stories: list[CuratedStory] = Field(default_factory=list)
    dialogue: Dialogue | None = None
    script_review: ScriptReview | None = None
    script_revisions: int = 0
    script: Script | None = None


def _build_script(
    state: PodcastState,
    dialogue: Dialogue,
    language: str,
) -> Script:
    """Assemble an immutable Script from workflow state and validated Dialogue."""
    return Script(
        published_at=state.episode_date,
        title=dialogue.title,
        summary=dialogue.summary,
        language=language,
        segments=state.segments,
        turns=dialogue.turns,
    )


async def _curate_node(
    state: PodcastState,
    runtime: Runtime[PodcastContext],
) -> dict[str, object]:
    """Rank and hydrate the previous day's Stories via Jev Curator."""
    ctx = runtime.context
    news_day = state.episode_date - timedelta(days=1)
    curator = Curator(
        api_key=ctx.openrouter_api_key,
        model=ctx.curator_model,
        source=ctx.source,
        fetcher=ctx.fetcher,
        recent_episodes=ctx.recent_episodes,
        client=ctx.client,
    )
    segments, curated_stories = await curator.curate(news_day)
    logger.info(
        "Curated %d stories for %s (lead: %s)",
        len(curated_stories),
        news_day.isoformat(),
        segments[0].title,
    )
    return {
        "segments": segments,
        "curated_stories": curated_stories,
    }


async def _write_node(
    state: PodcastState,
    runtime: Runtime[PodcastContext],
) -> dict[str, object]:
    """Invoke the Writer subagent and store the initial Dialogue and Script."""
    ctx = runtime.context
    prompt = format_writer_prompt(state.episode_date, state.curated_stories)
    result = await writer.ainvoke(
        {"messages": [{"role": "user", "content": prompt}]},
        context=WriterContext(personas=ctx.personas, language=ctx.language),
    )
    dialogue: Dialogue = result["structured_response"]
    logger.info(
        "Wrote Script '%s' (%d turns, %d spoken words)",
        dialogue.title,
        len(dialogue.turns),
        dialogue.spoken_word_count,
    )
    return {
        "dialogue": dialogue,
        "script": _build_script(state, dialogue, ctx.language),
    }


async def _review_node(
    state: PodcastState,
    runtime: Runtime[PodcastContext],
) -> dict[str, object]:
    """Review the current Dialogue draft and emit a structured ScriptReview."""
    ctx = runtime.context
    if state.dialogue is None:
        msg = "Cannot review Script before Dialogue is generated."
        raise ValueError(msg)
    lead_story_title = state.segments[0].title if state.segments else None
    prompt = format_review_prompt(state.dialogue, lead_story_title=lead_story_title)
    result = await script_reviewer.ainvoke(
        {"messages": [{"role": "user", "content": prompt}]},
        context=ScriptReviewContext(personas=ctx.personas, language=ctx.language),
    )
    review: ScriptReview = result["structured_response"]
    if review.approved:
        logger.info(
            "Script approved after %d revision(s).",
            state.script_revisions,
        )
    elif state.script_revisions >= MAX_SCRIPT_REVISIONS:
        logger.warning(
            "Script still unapproved after %d revision(s); "
            "proceeding with latest draft. Feedback: %s",
            state.script_revisions,
            review.feedback,
        )
    else:
        logger.info(
            "Script rejected on revision %d/%d: %s",
            state.script_revisions,
            MAX_SCRIPT_REVISIONS,
            review.feedback,
        )
    return {"script_review": review}


async def _edit_node(
    state: PodcastState,
    runtime: Runtime[PodcastContext],
) -> dict[str, object]:
    """Apply surgical edits from the latest ScriptReview feedback."""
    ctx = runtime.context
    if state.dialogue is None or state.script_review is None:
        msg = "Cannot edit Script without a draft Dialogue and ScriptReview."
        raise ValueError(msg)
    prompt = format_editor_prompt(state.dialogue, state.script_review.feedback)
    result = await script_editor.ainvoke(
        {"messages": [{"role": "user", "content": prompt}]},
        context=EditorContext(personas=ctx.personas, language=ctx.language),
    )
    dialogue: Dialogue = result["structured_response"]
    revisions = state.script_revisions + 1
    logger.info(
        "Edited Script '%s' (revision %d/%d, %d turns, %d spoken words)",
        dialogue.title,
        revisions,
        MAX_SCRIPT_REVISIONS,
        len(dialogue.turns),
        dialogue.spoken_word_count,
    )
    return {
        "dialogue": dialogue,
        "script_revisions": revisions,
        "script": _build_script(state, dialogue, ctx.language),
    }


def _route_after_review(state: PodcastState) -> str:
    """Route to edit_script on rejection while below the revision cap, else END."""
    if (
        state.script_review is not None
        and not state.script_review.approved
        and state.script_revisions < MAX_SCRIPT_REVISIONS
    ):
        return "edit_script"
    return END


podcast_graph = (
    StateGraph(PodcastState, context_schema=PodcastContext)
    .add_node("curate", _curate_node)
    .add_node("write_script", _write_node)
    .add_node("review_script", _review_node)
    .add_node("edit_script", _edit_node)
    .add_edge(START, "curate")
    .add_edge("curate", "write_script")
    .add_edge("write_script", "review_script")
    .add_conditional_edges(
        "review_script",
        _route_after_review,
        {"edit_script": "edit_script", END: END},
    )
    .add_edge("edit_script", "review_script")
    .compile()
)
