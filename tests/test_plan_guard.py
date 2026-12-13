"""MEDIADB (U12a): the plan guard's REGISTRY, checked on every host (no
docker): each allowed whole read says why, names only media tables, and is
looked at again by its date -- past it, the suite fails until someone does."""

from __future__ import annotations

import dataclasses
import datetime as dt
from types import SimpleNamespace

import pytest

import plan_guard
from plan_guard import LOOK_AGAIN, REGISTRY, Allowed, check_registry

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


def test_an_expired_registry_entry_fails_the_suite(monkeypatch: pytest.MonkeyPatch) -> None:
    """The day after an entry's date the suite fails, naming the entry, until
    someone looks at its whole read again and moves the date."""
    _on(monkeypatch, LOOK_AGAIN + dt.timedelta(days=1))
    with pytest.raises(AssertionError, match="look again") as failed:
        check_registry()
    assert all(entry.statement in str(failed.value) for entry in REGISTRY)


def test_an_entry_is_current_through_its_own_date(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, LOOK_AGAIN)
    check_registry()


def test_only_the_expired_entry_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, LOOK_AGAIN)
    late = dataclasses.replace(
        REGISTRY[0], statement="^SELECT late", until=LOOK_AGAIN - dt.timedelta(days=1)
    )
    with pytest.raises(AssertionError, match="look again") as failed:
        check_registry((late, *REGISTRY[1:]))
    assert "^SELECT late" in str(failed.value)
    assert REGISTRY[1].statement not in str(failed.value)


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
