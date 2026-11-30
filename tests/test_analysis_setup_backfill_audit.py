"""
Adversarial audit tests for the analysis-setup backfill and the migration CLI
(issue #61). Complements the frozen ``tests/test_analysis_setup_backfill.py``.
"""

import pytest
from sqlalchemy import create_engine, inspect, text

from tests.test_analysis_setup_backfill import (
    OTHER_USER,
    USER,
    ZERO_COUNTS,
    _collection,
    _extraction,
    _get,
    _model,
    _outcome,
    _run,
    _setups,
    _snapshot,
    _t,
)


def _assert_consistent():
    """Every collection and model has a setup; models with a collection sit
    in the same setup and extraction as that collection; models with an
    outcome sit in a setup of that outcome."""
    from quantimage2_backend_common.models import (
        AnalysisSetup,
        FeatureCollection,
        Model,
        db,
    )

    db.session.expire_all()
    for collection in FeatureCollection.query.all():
        assert collection.setup_id is not None
        setup = db.session.get(AnalysisSetup, collection.setup_id)
        assert setup.feature_extraction_id == collection.feature_extraction_id
    for model in Model.query.all():
        assert model.setup_id is not None
        setup = db.session.get(AnalysisSetup, model.setup_id)
        assert setup.feature_extraction_id == model.feature_extraction_id
        if model.label_category_id is not None:
            assert setup.label_category_id == model.label_category_id
            if model.feature_collection_id is not None:
                coll = db.session.get(FeatureCollection, model.feature_collection_id)
                assert coll.setup_id == model.setup_id


class TestBackfillAudit:
    def test_collection_spanning_three_outcomes_gets_two_copies(self, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        e = _extraction()
        o1, o2, o3 = _outcome("A"), _outcome("B"), _outcome("C")
        c = _collection(e, "Shared")
        m1 = _model(e, o1, c, created_at=_t(1))
        m2 = _model(e, o2, c, created_at=_t(3))  # newest -> home
        m3 = _model(e, o3, c, created_at=_t(2))

        counts = _run()

        assert counts["legacy_setups"] == 3
        assert counts["collections_copied"] == 2
        assert counts["collections_assigned"] == 1
        assert counts["models_assigned"] == 3
        [s2] = _setups(label_category_id=o2)
        assert _get("FeatureCollection", c).setup_id == s2.id
        assert _get("Model", m2).feature_collection_id == c
        for model_id, outcome in ((m1, o1), (m3, o3)):
            model = _get("Model", model_id)
            [setup] = _setups(label_category_id=outcome)
            assert model.setup_id == setup.id
            assert model.feature_collection_id != c
            copy = _get("FeatureCollection", model.feature_collection_id)
            assert copy.setup_id == setup.id
            assert copy.name == "Shared"
        assert FeatureCollection.query.count() == 3
        _assert_consistent()

    def test_three_outcomes_dry_run_counts_equal_real_run(self, db_session):
        e = _extraction()
        o1, o2, o3 = _outcome("A"), _outcome("B"), _outcome("C")
        c = _collection(e)
        _model(e, o1, c, created_at=_t(1))
        _model(e, o2, c, created_at=_t(3))
        _model(e, o3, c, created_at=_t(2))
        _model(e, o3, c, created_at=_t(4))

        before = _snapshot()
        dry = _run(dry_run=True)
        assert _snapshot() == before
        real = _run()

        assert dry == real

    def test_ties_in_created_at_still_give_a_consistent_result(self, db_session):
        e = _extraction()
        o1, o2 = _outcome("A"), _outcome("B")
        c = _collection(e)
        _model(e, o1, c, created_at=_t(1))
        _model(e, o2, c, created_at=_t(1))

        counts = _run()

        assert counts["legacy_setups"] == 2
        assert counts["collections_copied"] == 1
        _assert_consistent()
        assert _run() == ZERO_COUNTS

    def test_ties_in_split_recency_give_a_split_of_one_of_the_models(self, db_session):
        e = _extraction()
        o = _outcome()
        c = _collection(e)
        _model(e, o, c, created_at=_t(1), training=("P1", "P2"), test=("P3",))
        _model(e, o, c, created_at=_t(1), training=("P1", "P3"), test=("P2",))

        _run()

        [setup] = _setups()
        assert setup.mixed_splits is True
        assert (sorted(setup.training_patients), sorted(setup.test_patients)) in (
            (["P1", "P2"], ["P3"]),
            (["P1", "P3"], ["P2"]),
        )

    def test_extraction_with_only_all_features_models_has_no_unassigned(
        self, db_session
    ):
        e = _extraction()
        o = _outcome()
        m1 = _model(e, o, None, created_at=_t(1))
        m2 = _model(e, o, None, created_at=_t(2))

        counts = _run()

        assert counts == {
            **ZERO_COUNTS,
            "legacy_setups": 1,
            "models_assigned": 2,
            "outcomes_locked": 1,
        }
        [setup] = _setups()
        assert setup.kind == "legacy"
        assert _get("Model", m1).setup_id == setup.id
        assert _get("Model", m2).setup_id == setup.id

    def test_fulldataset_latest_model_gives_null_test(self, db_session):
        e = _extraction()
        o = _outcome()
        c = _collection(e)
        _model(e, o, c, created_at=_t(1))
        _model(
            e,
            o,
            c,
            created_at=_t(2),
            data_splitting_type="fulldataset",
            training=("P1", "P2", "P3", "P4"),
            test=None,
        )

        _run()

        [setup] = _setups()
        assert setup.data_splitting_type == "fulldataset"
        assert setup.test_patients is None
        assert setup.mixed_splits is True

    def test_already_locked_outcome_is_not_counted_again(self, db_session):
        from quantimage2_backend_common.models import LabelCategory, db

        e = _extraction()
        o = _outcome()
        category = db.session.get(LabelCategory, o)
        original = _t(-10)
        category.locked_at = original
        db.session.commit()
        _model(e, o, _collection(e), created_at=_t(1))

        counts = _run()

        assert counts["outcomes_locked"] == 0
        assert _get("LabelCategory", o).locked_at == original

    def test_unassigned_setups_are_per_extraction_and_owned_by_its_user(
        self, db_session
    ):
        e1 = _extraction(USER)
        e2 = _extraction(OTHER_USER)
        _collection(e1)
        _collection(e2)

        counts = _run()

        assert counts["unassigned_setups"] == 2
        owners = {s.feature_extraction_id: s.user_id for s in _setups()}
        assert owners == {e1: USER, e2: OTHER_USER}
        assert all(s.locked_at is None for s in _setups())
        assert all(s.label_category_id is None for s in _setups())

    def test_rerun_reuses_existing_unassigned_and_legacy_setups(self, db_session):
        e = _extraction()
        o = _outcome()
        c = _collection(e, "Used")
        _model(e, o, c, created_at=_t(1))
        _collection(e, "Unused")
        _run()
        n_setups = len(_setups())

        late_collection = _collection(e, "LateUnused")
        late_model = _model(e, o, c, created_at=_t(5))
        counts = _run()

        assert counts["legacy_setups"] == 0
        assert counts["unassigned_setups"] == 0
        assert counts["collections_unassigned"] == 1
        assert counts["models_assigned"] == 1
        assert len(_setups()) == n_setups
        [legacy] = _setups(kind="legacy")
        [unassigned] = _setups(kind="unassigned")
        assert _get("Model", late_model).setup_id == legacy.id
        assert _get("FeatureCollection", late_collection).setup_id == unassigned.id

    def test_rerun_with_new_outcome_on_assigned_collection_copies_it(self, db_session):
        e = _extraction()
        o1 = _outcome("A")
        c = _collection(e)
        _model(e, o1, c, created_at=_t(1))
        _run()

        o2 = _outcome("B")
        late = _model(e, o2, c, created_at=_t(5))
        counts = _run()

        assert counts["legacy_setups"] == 1
        assert counts["collections_copied"] == 1
        [s1] = _setups(label_category_id=o1)
        assert _get("FeatureCollection", c).setup_id == s1.id
        _assert_consistent()
        assert _get("Model", late).feature_collection_id != c

    def test_backfill_ignores_rows_of_new_standard_setups(self, db_session):
        """Rows created through the new routes already have a setup_id and
        must never be moved by a later backfill run."""
        from tests.test_analysis_setups import _make_locked_setup

        e = _extraction()
        o = _outcome()
        standard = _make_locked_setup(e, o)
        c = _collection(e)
        from quantimage2_backend_common.models import FeatureCollection, db

        db.session.get(FeatureCollection, c).setup_id = standard
        db.session.commit()

        counts = _run()

        assert counts == ZERO_COUNTS
        assert _get("FeatureCollection", c).setup_id == standard

    def test_large_mixed_fixture_is_fully_consistent(self, db_session):
        for _ in range(2):
            e = _extraction()
            o1, o2 = _outcome("A"), _outcome("B")
            c1, c2, c3 = _collection(e, "1"), _collection(e, "2"), _collection(e, "3")
            _model(e, o1, c1, created_at=_t(1))
            _model(e, o2, c1, created_at=_t(2))
            _model(e, o2, c2, created_at=_t(3), training=("P1",), test=("P2",))
            _model(e, o1, None, created_at=_t(4))
            _model(e, None, None, created_at=_t(5))

        _run()

        from quantimage2_backend_common.models import FeatureCollection, Model

        assert Model.query.filter(Model.setup_id.is_(None)).count() == 0
        assert (
            FeatureCollection.query.filter(FeatureCollection.setup_id.is_(None)).count()
            == 0
        )
        _assert_consistent()
        assert _run() == ZERO_COUNTS


# ===========================================================================
# Migration CLI schema step (on a throwaway SQLite file DB)
# ===========================================================================


@pytest.fixture
def legacy_engine(tmp_path):
    """A SQLite DB with the full schema minus what the migration adds."""
    from quantimage2_backend_common.models import db

    from sqlalchemy import event

    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")

    @event.listens_for(engine, "connect")
    def _collation(dbapi_conn, _record):
        dbapi_conn.create_collation("latin1_bin", lambda a, b: (a > b) - (a < b))

    db.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE analysis_setup"))
        conn.execute(text("ALTER TABLE label_category DROP COLUMN locked_at"))
    yield engine
    engine.dispose()


class TestMigrationSchema:
    def test_plan_lists_missing_table_and_column(self, legacy_engine):
        from scripts.migrate_analysis_setups import plan_schema

        descriptions = [d for d, _ in plan_schema(legacy_engine)]

        assert "table analysis_setup" in descriptions
        assert "column label_category.locked_at" in descriptions
        assert "column model.setup_id" not in descriptions

    def test_apply_then_replan_is_empty(self, legacy_engine):
        from scripts.migrate_analysis_setups import apply_schema, plan_schema

        apply_schema(legacy_engine, plan_schema(legacy_engine))

        assert plan_schema(legacy_engine) == []
        inspector = inspect(legacy_engine)
        assert inspector.has_table("analysis_setup")
        assert "locked_at" in {
            c["name"] for c in inspector.get_columns("label_category")
        }

    def test_cli_has_schema_only_and_dry_run_flags(self):
        import scripts.migrate_analysis_setups as cli

        source = open(cli.__file__).read()
        assert "--schema-only" in source
        assert "--dry-run" in source
