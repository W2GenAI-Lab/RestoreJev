"""RestoreJev: System One Decisions for Agentic Image Restoration."""

from .actions import (
    ACTION_SPACE_24,
    GOAL_TEXT,
    POOL_23,
    QUESTION,
    TOOL_DESC,
    TOOL_GROUP,
    factored_target_distribution,
    state_text,
)

__all__ = [
    "ACTION_SPACE_24",
    "GOAL_TEXT",
    "POOL_23",
    "QUESTION",
    "TOOL_DESC",
    "TOOL_GROUP",
    "DecisionResult",
    "RestoreJevRouter",
    "factored_target_distribution",
    "state_text",
]


def __getattr__(name: str):
    if name in ("DecisionResult", "RestoreJevRouter"):
        from . import router

        return getattr(router, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
