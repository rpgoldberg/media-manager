"""MEDIADB (U12a): the plan guard's REGISTRY, checked on every host (no
docker): each allowed whole read says why and names only media tables."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pytest

import plan_guard
from plan_guard import LOOK_AGAIN, REGISTRY, check_registry

pytestmark = pytest.mark.plan_guard


def test_the_registry_is_current() -> None:
    check_registry()


def test_an_overdue_registry_entry_warns_and_fails_no_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The day after an entry's date: every PR's CI runs this module, so an
    entry past its date asks for a look by a warning in the run's summary,
    never by failing a build whatever the build changes (an unregistered
    whole read still fails the guard)."""
    later = LOOK_AGAIN + dt.timedelta(days=1)

    class _Later(dt.date):
        @classmethod
        def today(cls) -> dt.date:
            return later

    monkeypatch.setattr(plan_guard, "dt", SimpleNamespace(date=_Later))
    with pytest.warns(UserWarning, match="look again") as warned:
        check_registry()
    assert len(warned) == len(REGISTRY)
