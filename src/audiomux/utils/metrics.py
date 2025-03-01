"""Small running-statistics helpers used by the training loop and examples."""

from __future__ import annotations


class AverageMeter:
    """Tracks a running average of a scalar quantity."""

    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def average(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0
