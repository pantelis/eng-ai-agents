"""What a specialist is told besides its observation."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


class UnsupportedContext(ValueError):  # noqa: N818 - reads as a statement where it is caught
    """A context field was set that the specialist was not trained with."""


@dataclass(frozen=True)
class Context:
    """The prompt of a specialist. Every field except the task is optional.

    Args:
        task: the instruction. For the claw machine, word ids (n, words), one row per machine.
        subtask: the next step of the task, in the same form.
        subgoal: an image of the state to reach.
        quality: requested quality, from 1 to 5.
        mistake: False asks for an episode without a mistake.
        speed: requested episode length in steps.
        control_mode: name of the action space.
    """

    task: Any
    subtask: Any = None
    subgoal: Any = None
    quality: int | None = None
    mistake: bool | None = None
    speed: int | None = None
    control_mode: str | None = None

    def check(self, supported: list[str]) -> None:
        """Raise UnsupportedContext if a field is set that is not in supported.

        Args:
            supported: names of the fields the specialist was trained with, besides the task.
        """
        extra = [f.name for f in fields(self)[1:] if getattr(self, f.name) is not None and f.name not in supported]
        if extra:
            raise UnsupportedContext(
                f"this specialist was not trained with: {', '.join(extra)}. It reads: {', '.join(['task', *supported])}"
            )
