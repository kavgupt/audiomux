"""The task registry: names and reserved token ids.

audiomux reserves the first ``num_tasks`` token ids for task markers and shifts
every audio token up by that amount, so a sequence looks like::

    [<task token>, <audio token>, <audio token>, ...]
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_TASKS: tuple[str, ...] = ("generate", "enhance", "separate")


@dataclass(frozen=True)
class TaskSpec:
    """A task name paired with the token id that conditions the model."""

    name: str
    token_id: int


class TaskRegistry:
    """Maps task names to reserved token ids and back."""

    def __init__(self, task_names: Sequence[str] = DEFAULT_TASKS) -> None:
        names = tuple(task_names)
        if not names:
            raise ValueError("at least one task is required")
        if len(set(names)) != len(names):
            raise ValueError("task names must be unique")
        self._specs: dict[str, TaskSpec] = {
            name: TaskSpec(name, index) for index, name in enumerate(names)
        }

    @property
    def num_tasks(self) -> int:
        return len(self._specs)

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def token_id(self, name: str) -> int:
        if name not in self._specs:
            raise KeyError(f"unknown task {name!r}")
        return self._specs[name].token_id

    def name_of(self, token_id: int) -> str:
        for spec in self._specs.values():
            if spec.token_id == token_id:
                return spec.name
        raise KeyError(f"no task with token id {token_id}")
