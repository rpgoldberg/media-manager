"""MEDIADB (U12a): the plan guard's REGISTRY, checked on every host (no
docker): each allowed whole read says why and names only media tables."""

from __future__ import annotations

import dataclasses
import datetime as dt
import warnings
from types import SimpleNamespace

import pytest

import plan_guard
from plan_guard import LOOK_AGAIN, REGISTRY, Allowed, RegistryOverdue, check_registry

pytestmark = pytest.mark.plan_guard


def _on(monkeypatch: pytest.MonkeyPatch, day: dt.date) -> None:
    """The guard's today is ``day``."""

    class _Day(dt.date):
        @classmethod
        def today(cls) -> dt.date:
            return day

    monkeypatch.setattr(plan_guard, "dt", SimpleNamespace(date=_Day))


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


def test_an_entry_is_current_through_its_own_date(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, LOOK_AGAIN)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RegistryOverdue)
        check_registry()


def test_only_the_overdue_entry_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, LOOK_AGAIN)
    late = dataclasses.replace(
        REGISTRY[0], statement="^SELECT late", until=LOOK_AGAIN - dt.timedelta(days=1)
    )
    with pytest.warns(RegistryOverdue) as warned:
        check_registry((late, *REGISTRY[1:]))
    assert [str(w.message) for w in warned] == [f"look again (due {late.until}): ^SELECT late"]


@pytest.mark.parametrize(
    "entry",
    [
        Allowed("^SELECT", frozenset({"images"}), "  ", LOOK_AGAIN),
        Allowed("^SELECT", frozenset({"not_a_media_table"}), "why", LOOK_AGAIN),
    ],
    ids=["no why", "not a media table"],
)
def test_an_entry_without_a_why_or_off_the_media_tables_fails(entry: Allowed) -> None:
    with pytest.raises(AssertionError):
        check_registry((entry,))
