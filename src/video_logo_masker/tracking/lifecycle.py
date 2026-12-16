"""Visibility hysteresis for a single reference-matched target."""

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_logo_masker.detection.reference import ReferenceMatch


class LogoState(StrEnum):
    ABSENT = "absent"
    ENTERING = "entering"
    SETTLED = "settled"
    EXITING = "exiting"
    REAPPEARING = "reappearing"


class LogoLifecycle:
    """Use only current visual evidence for masks while debouncing state changes."""

    def __init__(self) -> None:
        self.state = LogoState.ABSENT
        self.last: ReferenceMatch | None = None
        self._seen = False
        self._stable = self._misses = 0

    def update(self, match: "ReferenceMatch | None") -> LogoState:
        if match is None:
            self._misses += 1
            self._stable = 0
            if self.last is not None and self._misses == 1:
                self.state = LogoState.EXITING
            else:
                self.state = LogoState.ABSENT
                self.last = None
            return self.state

        prior = self.last
        if prior is None:
            self.state = LogoState.REAPPEARING if self._seen else LogoState.ENTERING
        else:
            old, new = prior.bbox, match.bbox
            same = old == new
            self._stable = self._stable + 1 if same else 0
            shrinking = (new.x2 - new.x1) * (new.y2 - new.y1) < (old.x2 - old.x1) * (old.y2 - old.y1)
            weakening = match.confidence < prior.confidence - 0.06
            if self.state in {LogoState.SETTLED, LogoState.EXITING} and (shrinking or weakening):
                self.state = LogoState.EXITING
            elif self._stable >= 2:
                self.state = LogoState.SETTLED
            elif not same and self.state is LogoState.SETTLED:
                self.state = LogoState.ENTERING
        self._seen = True
        self._misses = 0
        self.last = match
        return self.state
