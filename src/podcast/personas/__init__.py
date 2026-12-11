"""Persona soul definitions loaded by Settings and editorial prompts."""

from functools import cache
from importlib import resources


@cache
def load_persona_soul(name: str) -> str:
    """Load the markdown soul text for a named Persona."""
    return (
        resources.files(__package__)
        .joinpath(f"{name.lower()}.md")
        .read_text("utf-8")
        .strip()
    )


__all__ = ["load_persona_soul"]
