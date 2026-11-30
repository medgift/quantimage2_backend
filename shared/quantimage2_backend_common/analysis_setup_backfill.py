"""
Backfill of analysis setups (issue #61) for collections and models created
before setups existed (``setup_id IS NULL``).

Rules:

- One locked **legacy** setup per (extraction, outcome) that has models. Its
  owner is the extraction's user, its split is the split of its most recent
  model, ``mixed_splits`` tells whether its models used more than one split,
  and its outcome gets ``locked_at``.
- A collection whose models span several outcomes stays in the setup of its
  most recent model and is copied into each other outcome's setup; those
  models are re-pointed to the copy.
- Collections without (outcome) models and models without an outcome go to
  one **unassigned** setup per extraction (no outcome, never locked).

Only rows with ``setup_id IS NULL`` are touched, existing legacy/unassigned
setups are reused, so a second run changes nothing. Existing IDs and the old
split columns are never modified. SQLAlchemy Core plus Python grouping only,
so the same code runs on SQLite (tests) and MySQL 5.7 (prod). The caller owns
the transaction: this function never commits.
"""

from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

from sqlalchemy import select, update

from quantimage2_backend_common.const import (
    DATA_SPLITTING_TYPES,
    TRAIN_TEST_SPLIT_TYPES,
)
from quantimage2_backend_common.models import (
    ANALYSIS_SETUP_KINDS,
    AnalysisSetup,
    FeatureCollection,
    FeatureExtraction,
    LabelCategory,
    Model,
    _utcnow,
)

COUNT_KEYS = (
    "legacy_setups",
    "mixed_split_setups",
    "unassigned_setups",
    "collections_assigned",
    "collections_copied",
    "collections_unassigned",
    "models_assigned",
    "outcomes_locked",
)

UNASSIGNED_SETUP_NAME = "Unassigned"
LEGACY_SETUP_SUFFIX = " (legacy)"
NAME_MAX_LENGTH = 255

# Collection columns that a copy does not inherit
_NOT_COPIED_COLLECTION_COLUMNS = ("id", "created_at", "updated_at", "setup_id")


def _recency(model_row) -> Tuple[datetime, int]:
    """Sort key: most recent = latest created_at, ties broken by highest id."""
    return (model_row.created_at or datetime.min, model_row.id)


def _model_split_key(model_row) -> tuple:
    return AnalysisSetup.split_key(
        model_row.data_splitting_type or DATA_SPLITTING_TYPES.TRAINTESTSPLIT.value,
        model_row.training_patient_ids,
        model_row.test_patient_ids,
    )


class _Writer:
    """Performs the inserts/updates, or only hands out placeholder IDs in a dry
    run, so both modes follow exactly the same code path and counts."""

    def __init__(self, connection, dry_run: bool):
        self.connection = connection
        self.dry_run = dry_run
        self._next_fake_id = -1

    def insert(self, table, values: Dict[str, Any]) -> int:
        if self.dry_run:
            fake_id = self._next_fake_id
            self._next_fake_id -= 1
            return fake_id
        result = self.connection.execute(table.insert().values(**values))
        return result.inserted_primary_key[0]

    def update_ids(self, table, ids, values: Dict[str, Any]):
        ids = list(ids)
        if self.dry_run or not ids:
            return
        self.connection.execute(
            update(table).where(table.c.id.in_(ids)).values(**values)
        )


def backfill_analysis_setups(connection, dry_run: bool = False) -> Dict[str, int]:
    """Assign every collection and model without a setup to a legacy or
    unassigned analysis setup. Returns the counts of what was (or, with
    ``dry_run``, would be) created/assigned. Never commits."""
    counts = {key: 0 for key in COUNT_KEYS}
    writer = _Writer(connection, dry_run)

    setup_t = AnalysisSetup.__table__
    collection_t = FeatureCollection.__table__
    model_t = Model.__table__
    outcome_t = LabelCategory.__table__
    extraction_t = FeatureExtraction.__table__

    # --- Pending rows ------------------------------------------------------
    pending_models = connection.execute(
        select(
            model_t.c.id,
            model_t.c.created_at,
            model_t.c.feature_extraction_id,
            model_t.c.label_category_id,
            model_t.c.feature_collection_id,
            model_t.c.data_splitting_type,
            model_t.c.train_test_split_type,
            model_t.c.training_patient_ids,
            model_t.c.test_patient_ids,
        ).where(model_t.c.setup_id.is_(None))
    ).all()
    pending_collections = {
        row.id: row
        for row in connection.execute(
            select(collection_t).where(collection_t.c.setup_id.is_(None))
        ).all()
    }
    if not pending_models and not pending_collections:
        return counts

    # --- Reference data ----------------------------------------------------
    extraction_owner = {
        row.id: row.user_id
        for row in connection.execute(
            select(extraction_t.c.id, extraction_t.c.user_id)
        ).all()
    }
    outcomes = {
        row.id: row
        for row in connection.execute(
            select(outcome_t.c.id, outcome_t.c.name, outcome_t.c.locked_at)
        ).all()
    }
    collection_setup = {
        row.id: row.setup_id
        for row in connection.execute(
            select(collection_t.c.id, collection_t.c.setup_id)
        ).all()
    }
    legacy_setup_by_key: Dict[Tuple[int, int], int] = {}
    unassigned_setup_by_extraction: Dict[int, int] = {}
    for row in connection.execute(
        select(
            setup_t.c.id,
            setup_t.c.kind,
            setup_t.c.feature_extraction_id,
            setup_t.c.label_category_id,
        ).order_by(setup_t.c.id)
    ).all():
        if row.kind == ANALYSIS_SETUP_KINDS.LEGACY.value:
            legacy_setup_by_key.setdefault(
                (row.feature_extraction_id, row.label_category_id), row.id
            )
        elif row.kind == ANALYSIS_SETUP_KINDS.UNASSIGNED.value:
            unassigned_setup_by_extraction.setdefault(row.feature_extraction_id, row.id)

    now = _utcnow()

    def unassigned_setup(extraction_id: int) -> int:
        if extraction_id not in unassigned_setup_by_extraction:
            unassigned_setup_by_extraction[extraction_id] = writer.insert(
                setup_t,
                dict(
                    created_at=now,
                    updated_at=now,
                    user_id=extraction_owner[extraction_id],
                    feature_extraction_id=extraction_id,
                    label_category_id=None,
                    name=UNASSIGNED_SETUP_NAME,
                    kind=ANALYSIS_SETUP_KINDS.UNASSIGNED.value,
                    mixed_splits=False,
                    data_splitting_type=DATA_SPLITTING_TYPES.TRAINTESTSPLIT.value,
                    train_test_split_type=TRAIN_TEST_SPLIT_TYPES.AUTO.value,
                    training_patients=None,
                    test_patients=None,
                    locked_at=None,
                ),
            )
            counts["unassigned_setups"] += 1
        return unassigned_setup_by_extraction[extraction_id]

    # --- Classify pending models -------------------------------------------
    # Models whose extraction is unknown cannot get a setup (a setup needs an
    # extraction); they are left untouched.
    models_by_key = defaultdict(list)  # (extraction, outcome) -> [model rows]
    models_without_outcome = []
    for model in pending_models:
        if model.feature_extraction_id not in extraction_owner:
            continue
        if model.label_category_id in outcomes:
            models_by_key[
                (model.feature_extraction_id, model.label_category_id)
            ].append(model)
        else:
            models_without_outcome.append(model)

    # --- Legacy setups, one per (extraction, outcome) with models ----------
    legacy_setup_of_key: Dict[Tuple[int, int], int] = {}
    for key in sorted(models_by_key):
        extraction_id, outcome_id = key
        if key in legacy_setup_by_key:
            legacy_setup_of_key[key] = legacy_setup_by_key[key]
        else:
            models = models_by_key[key]
            latest = max(models, key=_recency)
            mixed = len({_model_split_key(m) for m in models}) > 1
            fulldataset = (
                latest.data_splitting_type == DATA_SPLITTING_TYPES.FULLDATASET.value
            )
            name = f"{outcomes[outcome_id].name}{LEGACY_SETUP_SUFFIX}"
            legacy_setup_of_key[key] = writer.insert(
                setup_t,
                dict(
                    created_at=now,
                    updated_at=now,
                    user_id=extraction_owner[extraction_id],
                    feature_extraction_id=extraction_id,
                    label_category_id=outcome_id,
                    name=name[:NAME_MAX_LENGTH],
                    kind=ANALYSIS_SETUP_KINDS.LEGACY.value,
                    mixed_splits=mixed,
                    data_splitting_type=(
                        DATA_SPLITTING_TYPES.FULLDATASET.value
                        if fulldataset
                        else DATA_SPLITTING_TYPES.TRAINTESTSPLIT.value
                    ),
                    train_test_split_type=(
                        latest.train_test_split_type
                        or TRAIN_TEST_SPLIT_TYPES.AUTO.value
                    ),
                    training_patients=latest.training_patient_ids,
                    test_patients=None if fulldataset else latest.test_patient_ids,
                    locked_at=now,
                ),
            )
            counts["legacy_setups"] += 1
            if mixed:
                counts["mixed_split_setups"] += 1

    # Lock the outcomes of the legacy setups that receive models
    outcomes_to_lock = sorted(
        {
            outcome_id
            for (_, outcome_id) in models_by_key
            if outcomes[outcome_id].locked_at is None
        }
    )
    writer.update_ids(outcome_t, outcomes_to_lock, dict(locked_at=now))
    counts["outcomes_locked"] += len(outcomes_to_lock)

    # --- Home setup of pending collections that have outcome models --------
    # A pending collection stays in the setup of its most recent outcome model.
    outcome_models_by_collection = defaultdict(list)
    for key, models in models_by_key.items():
        for model in models:
            if model.feature_collection_id in collection_setup:
                outcome_models_by_collection[model.feature_collection_id].append(
                    (model, legacy_setup_of_key[key])
                )

    home_setup: Dict[int, Optional[int]] = dict(collection_setup)
    assigned_collections = defaultdict(list)  # setup -> [collection ids]
    for collection_id in sorted(outcome_models_by_collection):
        if collection_id not in pending_collections:
            continue
        _, setup_id = max(
            outcome_models_by_collection[collection_id],
            key=lambda pair: _recency(pair[0]),
        )
        home_setup[collection_id] = setup_id
        assigned_collections[setup_id].append(collection_id)
        counts["collections_assigned"] += 1

    # --- Assign outcome models, copying collections where needed ----------
    model_setup = defaultdict(list)  # setup -> [model ids]
    repointed = defaultdict(list)  # (copy id, setup) -> [model ids]
    copies: Dict[Tuple[int, int], int] = {}  # (collection, setup) -> copy id
    for key in sorted(models_by_key):
        setup_id = legacy_setup_of_key[key]
        for model in sorted(models_by_key[key], key=lambda m: m.id):
            collection_id = model.feature_collection_id
            if (
                collection_id not in collection_setup
                or home_setup[collection_id] == setup_id
            ):
                model_setup[setup_id].append(model.id)
                continue
            if (collection_id, setup_id) not in copies:
                copies[(collection_id, setup_id)] = _copy_collection(
                    connection, writer, collection_t, collection_id, setup_id, now
                )
                counts["collections_copied"] += 1
            repointed[(copies[(collection_id, setup_id)], setup_id)].append(model.id)

    # --- Unassigned: models without outcome, collections left over --------
    for model in sorted(models_without_outcome, key=lambda m: m.id):
        model_setup[unassigned_setup(model.feature_extraction_id)].append(model.id)

    for collection_id in sorted(pending_collections):
        if home_setup[collection_id] is not None:
            continue
        extraction_id = pending_collections[collection_id].feature_extraction_id
        if extraction_id not in extraction_owner:
            continue
        assigned_collections[unassigned_setup(extraction_id)].append(collection_id)
        counts["collections_unassigned"] += 1

    # --- Write assignments -------------------------------------------------
    for setup_id, collection_ids in assigned_collections.items():
        writer.update_ids(collection_t, collection_ids, dict(setup_id=setup_id))
    for setup_id, model_ids in model_setup.items():
        writer.update_ids(model_t, model_ids, dict(setup_id=setup_id))
        counts["models_assigned"] += len(model_ids)
    for (copy_id, setup_id), model_ids in repointed.items():
        writer.update_ids(
            model_t,
            model_ids,
            dict(setup_id=setup_id, feature_collection_id=copy_id),
        )
        counts["models_assigned"] += len(model_ids)

    return counts


def _copy_collection(connection, writer, collection_t, collection_id, setup_id, now):
    """Insert a copy of a collection (same name, features and old split
    columns) into ``setup_id``; returns the new ID."""
    original = (
        connection.execute(
            select(collection_t).where(collection_t.c.id == collection_id)
        )
        .mappings()
        .one()
    )
    values = {
        column: value
        for column, value in original.items()
        if column not in _NOT_COPIED_COLLECTION_COLUMNS
    }
    values.update(created_at=now, updated_at=now, setup_id=setup_id)
    return writer.insert(collection_t, values)
