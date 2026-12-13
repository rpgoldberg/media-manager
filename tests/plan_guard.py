"""MEDIADB (U12a): the PLAN GUARD's shared machinery, for every test module
that checks the media tables are read by index, never whole
(tests/test_per_photo_plans_pg.py, tests/test_tier_plans_pg.py).

- the seeder: ``filled_postgres`` starts a disposable PostgreSQL at prod's
  major, migrates it to head and fills it (FILL) at ROWS scale;
- the check: ``captured`` records the statements a run sends, ``reads`` /
  ``walks`` EXPLAIN each one and name every read of a MEDIA_TABLES table
  that is no index probe bounded on the index's leading column;
- the planner costs (COSTS) the guard plans at: prod's and U5's;
- the REGISTRY of the whole reads allowed (per run, never per photo), each
  with why and until when, and ``guarded``: every read no entry allows.

Run the guard alone with ``pytest -m plan_guard`` (``make plan-guard``).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import os
import re
import string
import subprocess
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pytest
from app.models import PublicObject
from app.object_store import LocalObjectStore
from app.workers.mask import MASK_PIPELINE_VERSION
from app.workers.mask_policy import ImageOrigin
from app.workers.mask_seed import seed_clean_image, seed_with_retry
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from test_migration_chain_replay import PG_IMAGE, _run_alembic

#: prod's major, the same image as the migration test's server
IMAGE = PG_IMAGE
#: seconds the container lives at most (the module takes a few minutes)
LIFETIME = 1800
#: a throwaway server: nothing it writes needs to survive a crash
THROWAWAY = [
    *("-c", "fsync=off", "-c", "synchronous_commit=off", "-c", "full_page_writes=off"),
    *("-c", "shared_buffers=512MB", "-c", "max_wal_size=8GB"),
]
#: the shared VM's bound on a test's container (as every measurement here)
LIMITS = ["--memory=2g", "--memory-swap=2g", "--pids-limit=512"]
#: the harness's sessions run with no statement or idle limit of their own
UNBOUNDED = "-c statement_timeout=0 -c idle_in_transaction_session_timeout=0"
#: each filled engine's URL (a second engine on the same server, as the code's own)
URLS: dict[Engine, str] = {}
#: rows per media table (images, image_versions, public_objects' copies,
#: figure_galleries; image_masks 19 in 20 of them; public_object_images more)
ROWS = 320_000

#: The media tables a per-photo query may only probe.
MEDIA_TABLES = (
    "images",
    "image_versions",
    "public_objects",
    "public_object_images",
    "image_masks",
    "figure_galleries",
    "display_originals",
    "display_depictions",
    # IMGREND (tests/test_tier_plans_pg.py runs this guard over the tier lookups)
    "public_tiers",
    "tier_parents",
)

#: The display queue holds every image's original, 1 in 40 pending (1 in 80
#: of those still claimed), one depiction each (unlinked while pending).
#: Every 25th image is a second capture of the copy before it (multi-hop
#: links); 1 image in 97 soft-deleted, 1 gallery link in 89; 19 copies in 20
#: settled at this mask version (16 ok with a registered mask, 1 failed, 2
#: ineligible), the 20th not yet.
FILL = """
INSERT INTO images (sha256, pixel_sha256, mime, width, height, bytes, storage_key,
                    created_at, deleted_at)
  SELECT encode(sha256(convert_to('img:' || g, 'UTF8')), 'hex'),
         encode(sha256(convert_to('px:' || g, 'UTF8')), 'hex'),
         'image/jpeg', 4000, 3000, 2000000, 'orig/' || g, now(),
         CASE WHEN g % 97 = 0 THEN now() END
  FROM generate_series(1, $rows) g;
INSERT INTO image_versions (image_id, version_no, derived_from_version, transform_spec,
                            mime, storage_key, visibility, age_rating, created_at)
  SELECT id, 2, 1, '{}', 'image/jpeg', 'clean/' || id, 'public', 0, now() FROM images;
INSERT INTO public_objects (sha256, kind, mime, bytes, width, height, storage_key,
                            image_version_id, pixel_sha256, own_pixel_sha256, created_at)
  SELECT encode(sha256(convert_to('copy:' || v.image_id, 'UTF8')), 'hex'), 'sanitized',
         'image/jpeg', 1, 1, 1, 'copy/' || v.image_id, v.id, i.pixel_sha256,
         encode(sha256(convert_to('own:' || v.image_id, 'UTF8')), 'hex'), now()
  FROM image_versions v JOIN images i ON i.id = v.image_id;
INSERT INTO public_object_images (sha256, image_id)
  SELECT p.sha256, v.image_id FROM public_objects p
  JOIN image_versions v ON v.id = p.image_version_id;
INSERT INTO public_object_images (sha256, image_id)
  SELECT p.sha256, v.image_id + 1 FROM public_objects p
  JOIN image_versions v ON v.id = p.image_version_id
  WHERE v.image_id % 25 = 0 AND v.image_id < $rows;
INSERT INTO public_objects (sha256, kind, mime, bytes, width, height, storage_key, created_at)
  SELECT encode(sha256(convert_to('mask:' || g, 'UTF8')), 'hex'), 'mask', 'image/png',
         1, 1, 1, 'mask/' || g, now()
  FROM generate_series(1, $rows) g WHERE g % 20 BETWEEN 1 AND 16;
INSERT INTO image_masks (source_sha256, pipeline_version, status, mask_sha256,
                         created_at, updated_at)
  SELECT encode(sha256(convert_to('copy:' || g, 'UTF8')), 'hex'), '$version',
         CASE WHEN g % 20 BETWEEN 1 AND 16 THEN 'ok'
              WHEN g % 20 = 17 THEN 'failed' ELSE 'ineligible' END,
         CASE WHEN g % 20 BETWEEN 1 AND 16
              THEN encode(sha256(convert_to('mask:' || g, 'UTF8')), 'hex') END,
         now(), now()
  FROM generate_series(1, $rows) g WHERE g % 20 <> 0;
INSERT INTO figure_galleries (figure_id, source_url, image_id, position, source,
                              created_at, updated_at, deleted_at)
  SELECT 'fig-' || (id / 4), 'https://a.example/' || id || '.jpg', id, 0,
         CASE WHEN id % 3 = 0 THEN 'amiami' ELSE 'mfc' END, now(), now(),
         CASE WHEN id % 89 = 0 THEN now() END
  FROM images;
INSERT INTO display_originals (origin_sha256, storage_key, codec, first_seen_at, state,
                               attempts, claimed_until, force_seed, created_at, updated_at)
  SELECT encode(sha256(convert_to('img:' || g, 'UTF8')), 'hex'), 'raw/' || g, 'identity',
         now() - g * interval '1 second',
         CASE WHEN g % 40 = 0 THEN 'pending' WHEN g % 97 = 1 THEN 'stuck' ELSE 'seeded' END,
         0, CASE WHEN g % 80 = 0 THEN now() + interval '1 hour' END, false, now(), now()
  FROM generate_series(1, $rows) g;
INSERT INTO display_depictions (product_image_id, origin_sha256, product_id, origin_url,
                                source_site, first_seen_at, linked_at, reported_at, enqueued_at)
  SELECT md5('pi:' || g)::uuid::text, encode(sha256(convert_to('img:' || g, 'UTF8')), 'hex'),
         md5('prod:' || (g / 4))::uuid::text, 'https://a.example/' || g || '.jpg', 'mfc',
         now() - g * interval '1 second',
         CASE WHEN g % 40 <> 0 THEN now() END, CASE WHEN g % 40 <> 0 THEN now() END, now()
  FROM generate_series(1, $rows) g;
ANALYZE;
"""


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


@contextlib.contextmanager
def filled_postgres() -> Iterator[sessionmaker[Session]]:
    """A disposable postgres:17 (removed by its container id), migrated to
    head and filled (FILL). It shuts itself down after LIFETIME seconds, so
    a run killed before its teardown (pytest-timeout exits the process)
    leaves no container behind (--rm removes it once it stops)."""
    started = subprocess.run(
        ["docker", "run", "-d", "--rm", "-e", "POSTGRES_PASSWORD=postgres", *LIMITS]
        + ["-p", "127.0.0.1::5432", "--entrypoint", "timeout", IMAGE]
        + ["-s", "INT", str(LIFETIME), "docker-entrypoint.sh", "postgres", *THROWAWAY],
        capture_output=True,
        text=True,
    )
    if started.returncode != 0:
        pytest.skip(f"could not start postgres: {started.stderr}")
    container = started.stdout.strip()
    if log := os.environ.get("PG_TEST_CONTAINER_LOG"):  # the operator's: what to remove by id
        with open(log, "a") as out:
            out.write(f"{container}\n")
    try:
        port = (
            subprocess.run(
                ["docker", "port", container, "5432/tcp"],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.split()[0]
            .rsplit(":", 1)[-1]
        )
        url = f"postgresql+psycopg2://postgres:postgres@127.0.0.1:{port}/postgres"
        # the harness's own sessions: a limit the database sets (U5, later)
        # bounds the code under test, never the fill or the EXPLAINs
        engine = create_engine(url, pool_size=4, connect_args={"options": UNBOUNDED})
        deadline = time.monotonic() + 60
        while True:
            try:
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)
        up = _run_alembic("upgrade", "head", database_url=url)
        assert up.returncode == 0, up.stdout + up.stderr
        URLS[engine] = url
        with engine.begin() as conn:
            conn.exec_driver_sql("SET LOCAL session_replication_role = replica")  # no FK checks
            # no parameters: the driver passes the SQL's % (modulo) through as it is
            conn.execution_options(no_parameters=True).exec_driver_sql(
                string.Template(FILL).substitute(rows=ROWS, version=MASK_PIPELINE_VERSION)
            )
        yield sessionmaker(bind=engine, expire_on_commit=False)
        engine.dispose()
        URLS.pop(engine, None)
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, text=True)


# --------------------------------------------------------------------------
# the plan check
# --------------------------------------------------------------------------


def captured(engine: Engine, run: Callable[[], Any]) -> list[tuple[str, Any]]:
    """Every statement ``run`` sends through ``engine``, with its parameters."""
    statements: list[tuple[str, Any]] = []

    def record(*args: Any) -> None:
        statements.append((args[2], args[3]))  # (conn, cursor, statement, parameters, ...)

    event.listen(engine, "before_cursor_execute", record)
    try:
        run()
    finally:
        event.remove(engine, "before_cursor_execute", record)
    return statements


def leading_column(conn: Any, index: str) -> str:
    return str(
        conn.exec_driver_sql(
            "SELECT a.attname FROM pg_index i JOIN pg_attribute a"
            " ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]"
            " WHERE i.indexrelid = %(ix)s::regclass",
            {"ix": index},
        ).scalar_one()
    )


def whole_reads(conn: Any, node: dict[str, Any], used: set[str]) -> list[tuple[str, str]]:
    """Each read of a MEDIA_TABLES table in the plan ``node`` that is no index
    probe bounded on the index's leading column: a Seq Scan (parallel or
    not), or an index walked whole (no Index Cond, or one on a later
    column), as (the read, its table). ``used`` collects the indexes
    probed, as ``table.index``."""
    found: list[tuple[str, str]] = []
    table = node.get("Relation Name")
    if table in MEDIA_TABLES and node["Node Type"] != "ModifyTable":  # an UPDATE's target
        probes = [node] if "Index Name" in node else []
        stack = [] if probes else list(node.get("Plans", []))
        while stack:  # a Bitmap Heap Scan reads through its Bitmap Index Scans
            child = stack.pop()
            probes += [child] if child["Node Type"] == "Bitmap Index Scan" else []
            stack += child.get("Plans", [])
        bounded = bool(probes)
        for probe in probes:
            column = leading_column(conn, probe["Index Name"])
            bounded &= bool(re.search(rf"\(\(?{column}\b", probe.get("Index Cond", "")))
            used.add(f"{table}.{probe['Index Name']}")
        if not bounded:
            read = f"{node['Node Type']} on {table} {node.get('Index Name', '')}".strip()
            found.append((read, table))
    for child in node.get("Plans", []):
        found += whole_reads(conn, child, used)
    return found


def reads(
    factory: sessionmaker[Session],
    statements: list[tuple[str, Any]],
    used: set[str],
    cost: str | None = None,
) -> list[tuple[str, str, str]]:
    """(the read, its table, its statement) for each whole-table read of
    every SELECT, UPDATE and DELETE among ``statements``, planned at
    random_page_cost ``cost`` (None: the server's, prod's 4)."""
    walked: list[tuple[str, str, str]] = []
    with factory() as db:
        conn = db.connection()
        if cost is not None:
            conn.exec_driver_sql(f"SET LOCAL random_page_cost = {float(cost)}")
        for statement, parameters in statements:
            if not statement.lstrip().upper().startswith(("SELECT", "UPDATE", "DELETE")):
                continue
            explained = conn.exec_driver_sql(
                "EXPLAIN (FORMAT JSON) " + statement, parameters
            ).scalar_one()
            flat = " ".join(statement.split())
            walked += [
                (read, table, flat) for read, table in whole_reads(conn, explained[0]["Plan"], used)
            ]
    return walked


def walks(
    factory: sessionmaker[Session], statements: list[tuple[str, Any]], used: set[str]
) -> list[str]:
    """The whole-table reads of every SELECT, UPDATE and DELETE among
    ``statements``, each named with its statement."""
    return [f"{read}: {statement}" for read, _table, statement in reads(factory, statements, used)]


# --------------------------------------------------------------------------
# U12a: the registry of whole reads the guard allows, and the guard
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Allowed:
    """A whole read one statement may make: PER RUN, never per photo."""

    #: the statement, whitespace collapsed, as re.search finds it
    statement: str
    #: the tables it may read whole
    tables: frozenset[str]
    why: str
    #: looked at again by then: past it, every run warns until someone does
    until: dt.date


class RegistryOverdue(UserWarning):
    """A REGISTRY entry past its date: look at its whole read again."""


#: Prod scale, Nov 2026: display_originals 233 k rows (143 MB), display_depictions
#: 238 k (138 MB), cached; the whole media DB a few GB. Each entry is ONE read
#: per run (a sync every 15 minutes, a replay by hand), never one per photo.
LOOK_AGAIN = dt.date(2027, 2, 4)
_QUEUE = frozenset({"display_originals", "display_depictions"})
REGISTRY: tuple[Allowed, ...] = (
    Allowed(
        r"^SELECT count\(distinct\(display_depictions\.origin_sha256\)\) .*"
        r"display_depictions\.outcome = .* display_depictions\.reported_at >= ",
        frozenset({"display_depictions"}),
        "the REPORT's daily cap on FAILED reports: once per sync; no index on outcome",
        LOOK_AGAIN,
    ),
    Allowed(
        r"^SELECT display_depictions\.product_image_id, .* FROM display_depictions"
        r" JOIN display_originals .* WHERE display_depictions\.reported_at IS NULL",
        frozenset({"display_originals"}),
        "the REPORT's read of what is ready (LIMIT report_limit): once per sync, a hash"
        " join over the queue's originals",
        LOOK_AGAIN,
    ),
    Allowed(
        r"^UPDATE display_originals SET state=.* WHERE display_originals\.state = .*"
        r"EXISTS \(SELECT display_depictions\.product_image_id .*\.linked_at IS NULL",
        _QUEUE,
        "_relink: seeded originals with an unlinked depiction, once per sync",
        LOOK_AGAIN,
    ),
    Allowed(
        r"^DELETE FROM display_originals WHERE display_originals\.state IN .* NOT \(EXISTS",
        _QUEUE,
        "the PURGE of originals no depiction names, once per sync",
        LOOK_AGAIN,
    ),
    Allowed(
        r"^SELECT public_objects\.sha256 FROM public_objects LEFT OUTER JOIN image_versions",
        frozenset({"public_objects", "image_versions", "images", "public_object_images"}),
        "the replay's _dead_copies: one query per run (2.2 s at prod scale)",
        LOOK_AGAIN,
    ),
    Allowed(
        r"^SELECT public_objects\.sha256, image_versions\.image_id FROM public_objects"
        r" JOIN image_versions",
        frozenset({"public_objects", "image_versions"}),
        "the replay's index (load_plan): every clean copy, streamed, once per run",
        LOOK_AGAIN,
    ),
    Allowed(
        r"^SELECT public_object_images\.sha256, public_object_images\.image_id"
        r" FROM public_object_images JOIN public_objects",
        frozenset({"public_object_images", "public_objects"}),
        "the replay's index (load_plan): every capture link, streamed, once per run",
        LOOK_AGAIN,
    ),
    Allowed(
        r"^SELECT images\.id, images\.sha256 FROM images$",
        frozenset({"images"}),
        "the replay's index (load_plan): every original, streamed, once per run",
        LOOK_AGAIN,
    ),
    Allowed(
        r"^SELECT image_masks\.id, image_masks\.source_sha256, image_masks\.status,"
        r" image_masks\.mask_sha256 FROM image_masks",
        frozenset({"image_masks"}),
        "the replay's index (load_plan): every mask row, streamed, once per run",
        LOOK_AGAIN,
    ),
)


def check_registry(registry: tuple[Allowed, ...] = REGISTRY) -> None:
    """Each allowed whole read says why; past its date it warns."""
    today = dt.date.today()
    for entry in registry:
        assert entry.why.strip() and entry.tables <= set(MEDIA_TABLES), entry
        if entry.until < today:
            warnings.warn(
                f"look again (due {entry.until}): {entry.statement}", RegistryOverdue, stacklevel=1
            )


def allowed(read: tuple[str, str, str]) -> bool:
    _read, table, statement = read
    return any(
        table in entry.tables and re.search(entry.statement, statement) for entry in REGISTRY
    )


#: The planner costs the guard plans at: prod's today and U5's (NVMe).
COSTS = ("4", "1.1")


def guarded(
    factory: sessionmaker[Session], statements: list[tuple[str, Any]], used: set[str]
) -> list[str]:
    """Every whole read among ``statements`` at either planner cost that no
    REGISTRY entry allows, named with its cost and statement."""
    return sorted(
        {
            f"rpc {cost}: {read}: {statement}"
            for cost in COSTS
            for read, table, statement in reads(factory, statements, used, cost)
            if not allowed((read, table, statement))
        }
    )


# --------------------------------------------------------------------------
# photos to seed through the code under test
# --------------------------------------------------------------------------


def png(label: str, note: str | None = None) -> bytes:
    """A small picture of its own per ``label``; ``note`` makes other bytes
    of the same pixels (a second capture)."""
    shade = int(_sha(label)[:6], 16)
    picture = Image.new("RGB", (48, 64), (shade % 256, shade // 256 % 256, shade // 65536))
    picture.putpixel((3, 5), (255 - shade % 256, 0, 0))
    out = io.BytesIO()
    info = PngInfo()
    if note is not None:
        info.add_text("Comment", note)
    picture.save(out, format="PNG", pnginfo=info)
    return out.getvalue()


def seed_photo(db: Session, store: LocalObjectStore, data: bytes, n: str) -> PublicObject:
    return seed_with_retry(
        db,
        store,
        data,
        origins=[ImageOrigin(url=f"https://a.example/plan-{n}.png", source="amiami")],
        figure_id=f"plan-{n}",
        seed=seed_clean_image,
    )
