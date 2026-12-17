"""Counters that the agent cannot exceed."""

from __future__ import annotations


LIMITS = {"machine_episodes": 1500, "sim_steps": 400_000, "gradient_steps": 48_000}


class BudgetError(ValueError):
    """A call asked for more than is left."""


class Budget:
    """What may still be spent.

    Args:
        limits: {counter: largest total}.
    """

    def __init__(self, limits: dict[str, int]) -> None:
        self._left = dict(limits)

    def check(self, **amounts: int) -> None:
        """Raise BudgetError if one of the amounts is more than what is left; spend nothing."""
        for name, amount in amounts.items():
            if amount > self._left[name]:
                raise BudgetError(f"this needs {amount} {name}, and only {self._left[name]} are left")

    def spend(self, **amounts: int) -> None:
        """Subtract the amounts."""
        self.check(**amounts)
        for name, amount in amounts.items():
            self._left[name] -= amount

    def left(self) -> dict[str, int]:
        """What is left, by counter."""
        return dict(self._left)
