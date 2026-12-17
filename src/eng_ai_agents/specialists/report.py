"""What a batch of episodes showed, and the log that pages replay."""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import asdict, dataclass
from types import TracebackType
from typing import Any, TextIO


def wilson(successes: int, episodes: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval of a success rate.

    Args:
        successes: successful episodes.
        episodes: all episodes, at least 1.
        z: width in standard deviations; 1.96 gives 95%.

    Returns:
        the lower and upper end.
    """
    p = successes / episodes
    scale = 1 + z**2 / episodes
    middle = (p + z**2 / (2 * episodes)) / scale
    half = z * math.sqrt(p * (1 - p) / episodes + z**2 / (4 * episodes**2)) / scale
    return max(0.0, middle - half), min(1.0, middle + half)


@dataclass(frozen=True)
class Report:
    """Result of a batch of episodes. It describes what happened and names no cause.

    Args:
        episodes: episodes run.
        delivered: episodes that delivered the named square.
        rate: delivered / episodes.
        low: lower end of the 95% interval of the rate.
        high: upper end of the interval.
        failures: the other episodes, by how they ended.
        measurements: averages read from the images and from the claw.
        sim_steps: steps of all episodes together.
    """

    episodes: int
    delivered: int
    rate: float
    low: float
    high: float
    failures: dict[str, int]
    measurements: dict[str, float]
    sim_steps: int

    def to_dict(self) -> dict[str, Any]:
        """The report as plain values."""
        return asdict(self)


class EventLog:
    """A file with one JSON object per line; without a path, it does nothing.

    Args:
        path: the file, which is replaced.
    """

    def __init__(self, path: str | pathlib.Path | None) -> None:
        self._file: TextIO | None = None
        if path is not None:
            path = pathlib.Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("w")

    def write(self, event: str, **values: Any) -> None:
        """Add one line with the event's name and its values."""
        if self._file:
            self._file.write(json.dumps({"event": event, **values}) + "\n")

    def __enter__(self) -> EventLog:
        """Use the log in a with statement."""
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Close the file."""
        if self._file:
            self._file.close()
