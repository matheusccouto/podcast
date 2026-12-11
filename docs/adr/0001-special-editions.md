# ADR-0001: Special Editions Architecture Seams

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

Daily Episodes follow the *The Indicator from Planet Money* cadence: short (`5–8` minutes, `400–1,500` spoken words), timely daily news anchored on a lead Story plus tighter secondary beats.

Evergreen engineering discussions (for example, *"Do Repeat Yourself"*) fail the daily news gate yet make compelling occasional longer Episodes (`15–30` minutes, published every few days or on-demand) in the spirit of *Planet Money*: a single thematic question or narrative arc synthesized from 3–12 months of discussions rather than yesterday's headlines.

Per the Zen of Python (*Simple is better than complex; Now is better than never, although never is often better than right now*), we introduce only the backwards-compatible domain and Feed identity seams now, avoiding speculative agent or `Source` abstractions until building the first Special Edition.

## Decision

1. **Single Feed, shared downstream pipeline:** Special Editions publish to the same RSS `Feed` and reuse `Script` → `OpenRouterTTS` → `OpenRouterCoverGenerator` → `OpenRouterMediaReviewer` → `Feed.publish` unchanged.
2. **Minimal seams introduced now:**
   - `EpisodeKind = Literal["daily", "special"]` plus `kind: EpisodeKind = "daily"`, validated optional `slug` (`^[a-z0-9]+(?:-[a-z0-9]+)*$`, `max_length=120`), and `resolved_slug` on `Script` and `Episode` in `src/podcast/models.py`. Special Editions require an explicit `slug` so they never silently clobber a same-day Daily Episode.
   - `Feed.publish` and `Feed._render_rss` in `src/podcast/feed/__init__.py` key artifact filenames and RSS `<guid>` on `resolved_slug`, and publish Special Editions at `12:00 UTC` (vs `09:00 UTC` for Daily Episodes) so podcast clients sort same-day releases deterministically. Existing `episodes/*.json` archives remain 100% backwards-compatible.
3. **Explicitly deferred until the first Special Edition is built:**
   - Kind-scoped `Dialogue` word-budget schema (e.g. a `Dialogue` subclass with `ClassVar` min/max bounds passed to LangChain `ToolStrategy`, preserving Pydantic validation auto-retry rather than failing in `@after_agent`).
   - Multi-month topic-gathering `Source` query method (e.g., Algolia HN date-range/topic search + Exa research).
   - Special Edition Writer/Reviewer prompt variants (narrative arc vs daily briefing).
   - CLI subcommand/flag and scheduled/manual GitHub Actions workflow.

## Consequences

- Daily runs behave identically with zero extra configuration or runtime overhead, preserving `ToolStrategy(Dialogue)` auto-retry on word-budget violations.
- Existing `episodes/*.json` archives deserialize cleanly with `kind="daily"` and `slug=None`.
- When we build the first Special Edition, `Feed`, `Episode`, `Script`, `tts.py`, `cover/`, and `reviewer/media.py` require zero breaking changes.
