"""The claw machine as an agent sees it: one changed machine, one simulator, a budget and a set of versions."""

from __future__ import annotations

import json
import math
import pathlib
from collections.abc import Sequence
from typing import Any

from ..specialists.base import Specialist, save
from ..specialists.clawgrab.machine import T_MAX, USUAL, Settings
from ..specialists.clawgrab.recipes import Demos, Trained, clone, collect, dagger, grpo, ppo
from ..specialists.clawgrab.run import run
from ..specialists.report import Report
from .budget import LIMITS, Budget


Range = Sequence[float]
LEAST_EPISODES = 100  # episodes of each version before the check can pass
Z = 2.3  # standard errors by which a new version must be better; high enough for about ten repeated comparisons
MARGIN = 0.10  # largest loss on the usual machine that the check accepts
MOST_STEPS = 24_000  # gradient steps of one call
RANGES = {"position", "light", "size", "dynamics", "stacked", "usual_share"}
USES = {  # the arguments of train that each recipe reads
    "clone": {"demos", "gradient_steps", "fresh"},
    "dagger": {"sim_steps", "gradient_steps", "rounds"} | RANGES,
    "ppo": {"sim_steps"} | RANGES,
    "grpo": {"sim_steps"} | RANGES,
}


def passes(episodes: int, new: int, old: int, usual_loss: float) -> tuple[bool, str]:
    """The adoption check.

    Args:
        episodes: episodes that each version ran on the changed machine.
        new: episodes that the new version delivered.
        old: episodes that the current version delivered.
        usual_loss: delivery rate of the session's first version on the usual machine minus that of the new one.

    Returns:
        whether the new version may become current, and the reason in words.
    """
    if episodes < LEAST_EPISODES:
        return False, f"the check needs at least {LEAST_EPISODES} episodes of each version, and there are {episodes}"
    p, q = new / episodes, old / episodes
    error = math.sqrt((p * (1 - p) + q * (1 - q)) / episodes)
    need = Z * max(error, 1 / episodes)
    if p - q <= need:
        return False, f"the gain of {100 * (p - q):.1f} points is not above the {100 * need:.1f} points of noise"
    if usual_loss > MARGIN:
        return (
            False,
            f"it loses {100 * usual_loss:.1f} points on the usual machine since the start, and {100 * MARGIN:.0f} is the most",
        )
    return True, f"it gains {100 * (p - q):.1f} points, above the {100 * need:.1f} points of noise"


class Harness:
    """One session of an agent with a machine that may have changed.

    Args:
        folder: where versions, the event log and the submission are written.
        hidden: settings of the changed machine. No result, error or file shows them.
        versions: the specialists that exist at the start, by name.
        current: name of the one in use.
        limits: the budget.
        seed: seed of the session.
        device: where the machines run; by default the GPU when there is one.
        usual_episodes: episodes of each test on the usual machine.
    """

    def __init__(
        self,
        folder: str | pathlib.Path,
        hidden: Settings,
        versions: dict[str, Specialist],
        current: str,
        *,
        limits: dict[str, int] | None = None,
        seed: int = 0,
        device: str | None = None,
        usual_episodes: int = 300,
    ) -> None:
        self.folder = pathlib.Path(folder)
        if (self.folder / "events.jsonl").exists():
            raise FileExistsError(f"{folder} holds an earlier session; start in a new folder")
        self.folder.mkdir(parents=True, exist_ok=True)
        self._hidden, self._device, self._seed, self._batches = hidden, device, seed, 0
        self.versions, self.current, self._first = dict(versions), current, current
        self.budget = Budget(limits or LIMITS)
        self.demos: dict[str, Demos] = {}
        self.notes: list[dict[str, Any]] = []
        self.pairs: dict[tuple[str, str], dict[str, Any]] = {}
        self.submitted: str | None = None
        self._trained = 0
        self._usual_episodes = usual_episodes
        self._usual: dict[str, Report] = {}
        (self.folder / "events.jsonl").write_text("")
        for name, specialist in self.versions.items():
            save(specialist, self.folder / "versions" / name)

    # what every tool uses

    def _open(self) -> None:
        """Refuse any call after the submission."""
        if self.submitted is not None:
            raise ValueError("a version was submitted, so the session is over")

    def _get(self, version: str) -> Specialist:
        """The specialist of a version; "current" stands for the one in use."""
        name = self.current if version == "current" else version
        if name not in self.versions:
            raise ValueError(f"there is no version {version}; there are {sorted(self.versions)}")
        return self.versions[name]

    def _new_seed(self) -> int:
        """A seed that no earlier batch of this session used."""
        self._batches += 1
        return 1_000_000 * (self._seed + 1) + 1000 * self._batches

    def _done(self, tool: str, arguments: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """Write the call to the event log, and add what is left of the budget to its result."""
        result = {**result, "budget_left": self.budget.left()}
        with (self.folder / "events.jsonl").open("a") as f:
            f.write(json.dumps({"tool": tool, "arguments": arguments, "result": result}) + "\n")
        return result

    def _on_usual(self, name: str) -> Report:
        """Report of a version on the usual machine, measured once."""
        if name not in self._usual:
            self._usual[name] = run(self.versions[name], USUAL, self._usual_episodes, 77, device=self._device)
        return self._usual[name]

    def _on_changed(self, specialist: Specialist, episodes: int, seed: int) -> Report:
        """Report of a specialist on the changed machine."""
        return run(specialist, self._hidden, episodes, seed, hide_settings=True, device=self._device)

    # tools

    def read_card(self, version: str = "current") -> dict[str, Any]:
        """Facts about a version, the other versions, and the notes."""
        self._open()
        card = json.loads(self._get(version).card.to_json())
        result = {"card": card, "current": self.current, "versions": list(self.versions), "notes": self.notes}
        return self._done("read_card", {"version": version}, result)

    def run(self, version: str, episodes: int) -> dict[str, Any]:
        """Delivery rate and failures of a version on the changed machine."""
        self._open()
        specialist = self._get(version)
        if episodes < 1:
            raise ValueError("episodes must be at least 1")
        self.budget.check(machine_episodes=episodes)
        report = self._on_changed(specialist, episodes, self._new_seed())
        self.budget.spend(machine_episodes=episodes)
        result = {
            "episodes": episodes,
            "delivery_rate": round(report.rate, 3),
            "interval_95": [round(report.low, 3), round(report.high, 3)],
            "failures": report.failures,
        }
        return self._done("run", {"version": version, "episodes": episodes}, result)

    def look(self, version: str, episodes: int) -> dict[str, Any]:
        """Measurements from the images and the claw, next to those of the usual machine."""
        self._open()
        specialist = self._get(version)
        name = self.current if version == "current" else version
        if episodes < 1:
            raise ValueError("episodes must be at least 1")
        self.budget.check(machine_episodes=episodes)
        here = self._on_changed(specialist, episodes, self._new_seed()).measurements
        usual = self._on_usual(name).measurements
        self.budget.spend(machine_episodes=episodes)
        both = {k: {"here": round(here[k], 3), "usual": round(usual[k], 3)} for k in here}
        return self._done("look", {"version": version, "episodes": episodes}, {"measurements": both})

    def collect(
        self,
        steps: int,
        position: Range = (0, 0),
        light: Range = (0, 0),
        size: Range = (0, 0),
        dynamics: Range = (0, 0),
        stacked: float = 0.0,
        usual_share: float = 0.0,
    ) -> dict[str, Any]:
        """Record the expert's successful episodes in the simulator."""
        self._open()
        settings = _settings(position, light, size, dynamics, stacked, usual_share)
        self.budget.check(sim_steps=steps)
        data = collect(settings, steps, self._new_seed(), device=self._device)
        self.budget.spend(sim_steps=data.sim_steps)
        name = f"demos-{len(self.demos) + 1}"
        self.demos[name] = data
        arguments = {"steps": steps, **_shown(settings)}
        return self._done(
            "collect", arguments, {"demos": name, "labeled_steps": len(data.z), "sim_steps_used": data.sim_steps}
        )

    def train(
        self,
        recipe: str,
        version: str,
        *,
        demos: Sequence[str] = (),
        gradient_steps: int = 0,
        fresh: bool = False,
        sim_steps: int = 0,
        rounds: int = 3,
        position: Range = (0, 0),
        light: Range = (0, 0),
        size: Range = (0, 0),
        dynamics: Range = (0, 0),
        stacked: float = 0.0,
        usual_share: float = 0.0,
    ) -> dict[str, Any]:
        """Train a new version. gradient_steps is the total of the call, over all rounds of DAgger."""
        self._open()
        start, settings = self._get(version), _settings(position, light, size, dynamics, stacked, usual_share)
        arguments = {"recipe": recipe, "version": version, **_shown(settings)}
        cloning = recipe in ("clone", "dagger")
        if recipe not in ("clone", "dagger", "ppo", "grpo"):
            raise ValueError(f"there is no recipe {recipe}; there are clone, dagger, ppo and grpo")
        if cloning and not 1 <= gradient_steps <= MOST_STEPS:
            self.budget.check(gradient_steps=gradient_steps)
            raise ValueError(f"gradient_steps must be between 1 and {MOST_STEPS} per call, got {gradient_steps}")
        if recipe != "clone" and sim_steps < 3 * T_MAX:
            raise ValueError(f"{recipe} needs sim_steps, at least {3 * T_MAX}")
        given = {
            "demos": bool(demos),
            "gradient_steps": gradient_steps != 0,
            "fresh": fresh,
            "sim_steps": sim_steps != 0,
            "rounds": rounds != 3,  # noqa: PLR2004
            **dict.fromkeys(_shown(settings), True),
        }
        extra = sorted(name for name, is_given in given.items() if is_given and name not in USES[recipe])
        if extra:
            raise ValueError(f"{recipe} does not use {', '.join(extra)}; it uses {', '.join(sorted(USES[recipe]))}")
        seed = self._seed * 100 + self._trained
        if recipe == "clone":
            unknown = [d for d in demos if d not in self.demos]
            if unknown or not demos:
                raise ValueError(f"clone needs demos; unknown: {unknown}, recorded: {list(self.demos)}")
            self.budget.check(gradient_steps=gradient_steps)
            arguments |= {"demos": list(demos), "gradient_steps": gradient_steps, "fresh": fresh}
            made = clone(start, [self.demos[d] for d in demos], gradient_steps, seed=seed, fresh=fresh)
        elif recipe == "dagger":
            if not 1 <= rounds <= gradient_steps:
                raise ValueError("rounds must be at least 1 and at most gradient_steps")
            self.budget.check(sim_steps=sim_steps, gradient_steps=gradient_steps)
            arguments |= {"sim_steps": sim_steps, "gradient_steps": gradient_steps, "rounds": rounds}
            each = gradient_steps // rounds
            made = dagger(start, settings, sim_steps, rounds, each, seed=seed, device=self._device)
        else:
            self.budget.check(sim_steps=sim_steps)
            arguments |= {"sim_steps": sim_steps}
            made = {"ppo": ppo, "grpo": grpo}[recipe](start, settings, sim_steps, seed=seed, device=self._device)
        return self._done("train", arguments, self._add(made, version))

    def _add(self, made: Trained, parent: str) -> dict[str, Any]:
        """Charge for a new version and store it under a name that was never used."""
        self.budget.spend(sim_steps=made.sim_steps, gradient_steps=made.gradient_steps)
        self._trained += 1
        name = f"v{self._trained}"
        made.specialist.card.version = name
        made.specialist.card.parent = self.current if parent == "current" else parent
        self.versions[name] = made.specialist
        save(made.specialist, self.folder / "versions" / name)
        last = {k: round(v, 3) for k, v in made.history[-1].items()} if made.history else {}
        return {"version": name, "last_progress": last, "note": "not tested on the changed machine yet"}

    def compare(self, version: str, episodes: int) -> dict[str, Any]:
        """Run a version and the current one on the same episodes of the changed machine."""
        self._open()
        new, old = self._get(version), self._get("current")
        if version in ("current", self.current):
            raise ValueError("this is the current version; name another one")
        if episodes < 1:
            raise ValueError("episodes must be at least 1")
        self.budget.check(machine_episodes=2 * episodes)
        seed = self._new_seed()
        reports = [self._on_changed(s, episodes, seed) for s in (new, old)]
        usual = [self._on_usual(name).rate for name in (version, self.current, self._first)]
        self.budget.spend(machine_episodes=2 * episodes)
        pair = self.pairs.setdefault((version, self.current), {"episodes": 0, "new": 0, "old": 0, "usual_loss": 0.0})
        pair["episodes"] += episodes
        pair["new"] += reports[0].delivered
        pair["old"] += reports[1].delivered
        pair["usual_loss"] = usual[2] - usual[0]
        ok, reason = passes(**pair)
        result = {
            "episodes_of_each_so_far": pair["episodes"],
            "changed_machine": {
                version: round(pair["new"] / pair["episodes"], 3),
                self.current: round(pair["old"] / pair["episodes"], 3),
            },
            "usual_machine": {version: round(usual[0], 3), self.current: round(usual[1], 3)},
            "may_be_adopted": ok,
            "reason": reason,
        }
        return self._done("compare", {"version": version, "episodes": episodes}, result)

    def adopt(self, version: str) -> dict[str, Any]:
        """Make a version current, if it passed the check against the current one."""
        self._open()
        self._get(version)
        pair = self.pairs.get((version, self.current))
        if pair is None:
            raise ValueError(f"compare {version} with the current version {self.current} first")
        ok, reason = passes(**pair)
        if not ok:
            raise ValueError(f"{version} cannot be adopted: {reason}")
        self.current = version
        self.pairs.clear()
        for note in self.notes:
            note["verified"] = False
        return self._done("adopt", {"version": version}, {"current": version, "reason": reason})

    def note(self, text: str) -> dict[str, Any]:
        """Keep a note. Adopting a version marks all earlier notes as unverified."""
        self._open()
        self.notes.append({"text": text, "about": self.current, "verified": True})
        return self._done("note", {"text": text}, {"notes": len(self.notes)})

    def submit(self, reason: str) -> dict[str, Any]:
        """Hand in the current version and end the session."""
        self._open()
        self.finish(self.current, reason)
        return self._done("submit", {"reason": reason}, {"submitted": self.current})

    def finish(self, version: str, reason: str) -> None:
        """Record a version as the result. Scripts use this directly; the agent can only submit the current one."""
        self._get(version)
        self.submitted = version
        (self.folder / "submission.json").write_text(json.dumps({"version": version, "reason": reason}))


def _settings(
    position: Range, light: Range, size: Range, dynamics: Range, stacked: float, usual_share: float
) -> Settings:
    """Settings of the simulator from the ranges of a call."""
    for name, value in {"position": position, "light": light, "size": size, "dynamics": dynamics}.items():
        if len(value) != 2:  # noqa: PLR2004
            raise ValueError(f"{name} must be two numbers, low and high, got {list(value)}")
    return Settings(tuple(position), tuple(light), tuple(size), tuple(dynamics), stacked, usual_share)  # type: ignore[arg-type]


def _shown(settings: Settings) -> dict[str, Any]:
    """The simulator settings that the agent chose, without those it left as usual."""
    return {k: v for k, v in vars(settings).items() if v not in ((0.0, 0.0), 0.0)}
