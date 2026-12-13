# Schema review checklist

Use this for every new query, table, index or migration: the builder works through it before review, and the reviewer quotes it.

1. Every FK and every column the code sends in a `WHERE … =` has an index whose **leading** column it is (an index on `(a, b)` does not serve `WHERE b =`; `public_object_images (sha256, image_id)` did not serve `image_id`, the 2026-11-02 defect).
2. Anti-joins are `NOT EXISTS (SELECT 1 … WHERE t.k = outer.k)`, never `k NOT IN (subquery)` (Postgres hashes the whole subquery per call; and NULL semantics differ). `IN (list)` is bounded (≤ 1,000 values) or a `VALUES` join.
3. No `OR` whose sides belong to different tables of a join: split into `UNION ALL` (the 2026-11-03 footprint defect).
4. Soft-delete and state columns get **partial** indexes (`WHERE deleted_at IS NULL`, `WHERE state = 'captured'`) and the query repeats the exact predicate so the planner can use them (`product_image_pending` is the model; the five unused `product` browse indexes are the counter-example: predicate drift leaves an index unread).
5. Pagination is keyset (`WHERE (first_seen_at, id) < ($1, $2) ORDER BY first_seen_at DESC, id DESC LIMIT n` over an index in that order), never `OFFSET`.
6. `ORDER BY … LIMIT` has an index in that order, or the query sorts the whole table.
7. No function or cast on the indexed column (`lower(col)`, `col::text`, `value_json ->> 'x'`) without an expression index; JSONB predicates ride behind an equality on an indexed column (the spine's claim writer is fine because `(source_id, source_native_id)` leads).
8. Recursive and materialising CTEs name their seed rows by an index.
9. Every table expected to pass 10 k rows is in the plan guard's big-table list with a filler, and every query that touches it per request/row is in the registry; the PR shows the guard's output.
10. Index creation on a live table is `CONCURRENTLY`, outside the transaction, with the `lock_timeout` dance and the invalid-index re-run guard exactly as media migration 0008 does; `ANALYZE` after bulk loads.
11. Each new index earns its write cost: a unique constraint is integrity (keep); a lookup index with no caller is a cost (as of 2026-11: five unique-constraint indexes, 145-257 MB each, have 0 scans and stay, but the next one needs a reason in the migration docstring).
12. No `count(*)` over a big table in a request path; counts come from a ledger or `pg_class.reltuples`.
13. Transactions are short: no network or bucket I/O inside an open transaction (the seeder's 40–85 s runs are the thing `idle_in_transaction_session_timeout` is for).
14. The query carries its identity: `application_name` on the connection, the `/* fc: … */` tag on hot statements.
15. Any index whose expression or predicate reads a wide or JSON column blocks HOT updates for the whole table; use a stored generated column instead.
16. An array parameter the driver has already typed cannot be recast for partition pruning; bind a second parameter.
