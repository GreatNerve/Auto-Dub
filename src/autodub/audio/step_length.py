"""Chooses how much new sound is separated at a time: less means less delay, but more work."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

# Separating a step may take this much of the step's own length; the rest is left for the video,
# for speech and for the odd slow step.
LARGEST_SHARE_OF_STEP = 0.85
# So many late steps among the recent ones mean that this computer is not keeping up after all.
MOST_LATE_STEPS = 5
RECENT_STEPS = 50
# A shorter step returns after keeping up with it for this long. The wait doubles each time, so
# that a computer that is only just too slow does not keep changing.
FIRST_WAIT_MS = 30_000


class StepLength:
    """The shortest of a few step lengths that this computer keeps up with."""

    def __init__(self, choices_ms: tuple[int, ...]) -> None:
        """Take the choices, shortest first."""
        self._choices = choices_ms
        self._index = 0
        self._recent_were_late: deque[bool] = deque(maxlen=RECENT_STEPS)
        self._kept_up_ms = 0
        self._wait_ms = FIRST_WAIT_MS

    @property
    def step_ms(self) -> int:
        """The step length in use."""
        return self._choices[self._index]

    def choose(self, slow_step_ms: Callable[[int], float]) -> bool:
        """Try the choices. Returns False if not even the longest keeps up.

        Args:
            slow_step_ms: Returns how long a slow step takes at the given step length.
        """
        for index, step_ms in enumerate(self._choices):
            self._index = index
            taken_ms = slow_step_ms(step_ms)
            if taken_ms <= step_ms * LARGEST_SHARE_OF_STEP:
                return True
        return taken_ms < self.step_ms

    def changed_after(self, taken_ms: float) -> bool:
        """Note how long a step took. Returns True if another step length is used from now on."""
        self._recent_were_late.append(taken_ms > self.step_ms)
        is_longest = self._index == len(self._choices) - 1
        if not is_longest and sum(self._recent_were_late) >= MOST_LATE_STEPS:
            self._move(1)
            return True
        if self._index == 0:
            return False
        fits_shorter = taken_ms <= self._choices[self._index - 1] * LARGEST_SHARE_OF_STEP
        self._kept_up_ms = self._kept_up_ms + self.step_ms if fits_shorter else 0
        if self._kept_up_ms < self._wait_ms:
            return False
        self._wait_ms *= 2
        self._move(-1)
        return True

    def _move(self, places: int) -> None:
        self._index += places
        self._recent_were_late.clear()
        self._kept_up_ms = 0
