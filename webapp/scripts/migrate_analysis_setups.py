"""
Migrate the database to analysis setups (issue #61).

1. Create what is missing of the schema (checked with the SQLAlchemy
   inspector, so it is safe to run on a database that already has it):
   - the ``analysis_setup`` table,
   - ``feature_collection.setup_id`` and ``model.setup_id`` (FK to
     ``analysis_setup``, ON DELETE CASCADE),
   - ``label_category.locked_at``.
2. Backfill: sort every collection and model without a setup into legacy /
   unassigned setups (``backfill_analysis_setups``), in one transaction.

Idempotent: a second run creates nothing and assigns nothing. ``--dry-run``
runs no DDL and writes nothing; it prints what would be created and, when
the schema already exists, the counts a real run would produce.
``--schema-only`` creates the (additive, nullable) schema and stops, so the
backfill counts can be checked with ``--dry-run`` before writing any data.
Only counts are printed (no patient IDs).

Run inside the backend container (its working directory is webapp/), after a
DB backup:

    docker compose exec backend python -m scripts.migrate_analysis_setups --schema-only
    docker compose exec backend python -m scripts.migrate_analysis_setups --dry-run
    docker compose exec backend python -m scripts.migrate_analysis_setups
"""

import argparse
import sys
from typing import List, Tuple

from sqlalchemy import inspect, text

# (table, column, foreign key target or None)
NEW_COLUMNS = (
    ("feature_collection", "setup_id", "analysis_setup.id"),
    ("model", "setup_id", "analysis_setup.id"),
    ("label_category", "locked_at", None),
)


def _column_type(model_cls, column: str, dialect) -> str:
    return model_cls.__table__.c[column].type.compile(dialect=dialect)


def _add_column_statements(engine, table: str, column: str, target) -> List[str]:
    """DDL adding one nullable column (+ FK), for MySQL or SQLite."""
    from quantimage2_backend_common.models import (
        FeatureCollection,
        LabelCategory,
        Model,
    )

    model_cls = {
        "feature_collection": FeatureCollection,
        "model": Model,
        "label_category": LabelCategory,
    }[table]
    preparer = engine.dialect.identifier_preparer
    q_table, q_column = preparer.quote(table), preparer.quote(column)
    column_type = _column_type(model_cls, column, engine.dialect)

    if target is None:
        return [f"ALTER TABLE {q_table} ADD COLUMN {q_column} {column_type} NULL"]

    target_table, target_column = target.split(".")
    references = (
        f"REFERENCES {preparer.quote(target_table)} ({preparer.quote(target_column)})"
        " ON DELETE CASCADE ON UPDATE CASCADE"
    )
    if engine.dialect.name == "sqlite":
        # SQLite cannot add a constraint afterwards; an inline REFERENCES works
        return [
            f"ALTER TABLE {q_table} ADD COLUMN {q_column} {column_type} NULL "
            f"{references}"
        ]
    constraint = preparer.quote(f"fk_{table}_{column}")
    return [
        f"ALTER TABLE {q_table} ADD COLUMN {q_column} {column_type} NULL, "
        f"ADD CONSTRAINT {constraint} FOREIGN KEY ({q_column}) {references}"
    ]


def plan_schema(engine) -> List[Tuple[str, List[str]]]:
    """What is missing, as (description, DDL statements); the table first."""
    from quantimage2_backend_common.models import AnalysisSetup

    inspector = inspect(engine)
    plan = []
    if not inspector.has_table(AnalysisSetup.__tablename__):
        plan.append((f"table {AnalysisSetup.__tablename__}", []))
    for table, column, target in NEW_COLUMNS:
        existing = {c["name"] for c in inspector.get_columns(table)}
        if column not in existing:
            plan.append(
                (
                    f"column {table}.{column}",
                    _add_column_statements(engine, table, column, target),
                )
            )
    return plan


def apply_schema(engine, plan):
    from quantimage2_backend_common.models import AnalysisSetup

    for description, statements in plan:
        print(f"Creating {description}")
        if description.startswith("table "):
            AnalysisSetup.__table__.create(bind=engine, checkfirst=True)
            continue
        # MySQL DDL commits implicitly: one statement per transaction
        for statement in statements:
            with engine.begin() as connection:
                connection.execute(text(statement))


def print_counts(counts, dry_run: bool):
    title = "Backfill (dry run, nothing written)" if dry_run else "Backfill"
    print(f"{title}:")
    width = max(len(key) for key in counts)
    for key, value in counts.items():
        print(f"  {key.ljust(width)}  {value}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run no DDL and write nothing; print what would be done",
    )
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="create the missing schema only, without backfilling",
    )
    args = parser.parse_args(argv)

    from quantimage2_backend_common.analysis_setup_backfill import (
        backfill_analysis_setups,
    )
    from quantimage2_backend_common.flask_init import create_app
    from quantimage2_backend_common.models import db

    app = create_app()
    with app.app_context():
        engine = db.engine
        plan = plan_schema(engine)

        if args.dry_run:
            if plan:
                print("Schema changes that would be made:")
                for description, statements in plan:
                    print(f"  create {description}")
                    for statement in statements:
                        print(f"    {statement}")
                print(
                    "Backfill counts are only available once the schema exists "
                    "(run with --schema-only first)."
                )
                return 0
            print("Schema is up to date.")
            connection = engine.connect()
            try:
                counts = backfill_analysis_setups(connection, dry_run=True)
            finally:
                connection.rollback()
                connection.close()
            print_counts(counts, dry_run=True)
            return 0

        if plan:
            apply_schema(engine, plan)
        else:
            print("Schema is up to date.")

        if args.schema_only:
            return 0

        with engine.begin() as connection:
            counts = backfill_analysis_setups(connection)
        print_counts(counts, dry_run=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
