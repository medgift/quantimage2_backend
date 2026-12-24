"""
Tests for the analysis-setup backfill (issue #61):
``quantimage2_backend_common.analysis_setup_backfill.backfill_analysis_setups``.

Legacy data = collections and models whose ``setup_id`` is NULL (the schema
from ``db.create_all()`` already has the new columns). The backfill is called
the way the migration and the CLI call it: on a Core connection inside a
transaction it does not commit itself.

Setup names are not asserted (not part of the contract); kind, outcome,
mixed_splits, split, lock, membership and counts are.
"""

import datetime
import uuid

import pytest

USER = "test-user-uuid-1234"
OTHER_USER = "other-user-uuid-5678"
ALBUM = "alb-backfill"

COUNT_KEYS = {
    "legacy_setups",
    "mixed_split_setups",
    "unassigned_setups",
    "collections_assigned",
    "collections_copied",
    "collections_unassigned",
    "models_assigned",
    "outcomes_locked",
}
ZERO_COUNTS = {key: 0 for key in COUNT_KEYS}

T0 = datetime.datetime(2025, 1, 1, 12, 0, 0)


def _t(days):
    return T0 + datetime.timedelta(days=days)


# ---------------------------------------------------------------------------
# Legacy row helpers (no setup_id anywhere)
# ---------------------------------------------------------------------------


def _extraction(user_id=USER):
    from quantimage2_backend_common.models import FeatureExtraction

    extraction = FeatureExtraction(user_id=user_id, album_id=ALBUM)
    extraction.save_to_db()
    return extraction.id


def _outcome(name="Outcome", user_id=USER, label_type="Classification"):
    from quantimage2_backend_common.models import Label, LabelCategory, db

    category = LabelCategory(ALBUM, label_type, name, user_id)
    category.save_to_db()
    db.session.add(Label(category.id, "P1", {"Outcome": "1"}))
    db.session.commit()
    return category.id


def _collection(extraction_id, name="Coll", feature_ids=("f‑a‑b",), split=None):
    from quantimage2_backend_common.models import FeatureCollection

    split = split or {}
    collection = FeatureCollection(
        name,
        extraction_id,
        list(feature_ids),
        split.get("data_splitting_type", "traintest"),
        split.get("train_test_split_type", "automatic"),
        split.get("training_patients", ["P1", "P2"]),
        split.get("test_patients", ["P3"]),
    )
    collection.save_to_db()
    return collection.id


def _model(
    extraction_id,
    outcome_id,
    collection_id=None,
    *,
    created_at,
    data_splitting_type="traintest",
    train_test_split_type="automatic",
    training=("P1", "P2", "P3"),
    test=("P4",),
    user_id=USER,
):
    from quantimage2_backend_common.models import Model

    model = Model(
        name="legacy",
        best_algorithm="LogisticRegression",
        data_splitting_type=data_splitting_type,
        train_test_split_type=train_test_split_type,
        training_validation="CV",
        test_validation=None,
        best_data_normalization="StandardScaler",
        feature_selection=None,
        feature_names=["f1"],
        training_patient_ids=list(training) if training is not None else None,
        test_patient_ids=list(test) if test is not None else None,
        model_path=f"/tmp/quantimage2-test/models/{uuid.uuid4()}.joblib",
        training_metrics={"auc": {"mean": 0.7}},
        test_metrics=None,
        test_predictions=None,
        test_predictions_probabilities=None,
        train_predictions=None,
        train_predictions_probabilities=None,
        test_bootstrap_values=None,
        test_scores_values=None,
        test_feature_importances=None,
        user_id=user_id,
        album_id=ALBUM,
        label_category_id=outcome_id,
        feature_extraction_id=extraction_id,
        feature_collection_id=collection_id,
    )
    model.created_at = created_at
    model.updated_at = created_at
    model.save_to_db()
    return model.id


# ---------------------------------------------------------------------------
# Running and inspecting
# ---------------------------------------------------------------------------


def _run(dry_run=False):
    from quantimage2_backend_common.analysis_setup_backfill import (
        backfill_analysis_setups,
    )
    from quantimage2_backend_common.models import db

    db.session.commit()
    with db.engine.begin() as conn:
        counts = backfill_analysis_setups(conn, dry_run=dry_run)
    db.session.expire_all()
    assert set(counts) == COUNT_KEYS
    return dict(counts)


def _setups(**filters):
    from quantimage2_backend_common.models import AnalysisSetup

    return AnalysisSetup.query.filter_by(**filters).order_by(AnalysisSetup.id).all()


def _get(cls_name, row_id):
    from quantimage2_backend_common import models
    from quantimage2_backend_common.models import db

    return db.session.get(getattr(models, cls_name), row_id)


def _snapshot():
    """Every column of every row the backfill may touch."""
    from quantimage2_backend_common.models import (
        AnalysisSetup,
        FeatureCollection,
        LabelCategory,
        Model,
        db,
    )

    db.session.expire_all()
    snap = {}
    for cls in (AnalysisSetup, FeatureCollection, Model, LabelCategory):
        rows = db.session.execute(cls.__table__.select()).mappings().all()
        snap[cls.__tablename__] = sorted(
            (dict(row) for row in rows), key=lambda row: row["id"]
        )
    return snap


def _legacy_columns_snapshot():
    """Pre-existing columns of collections and models (but setup_id/updated_at)."""
    from quantimage2_backend_common.models import FeatureCollection, Model, db

    snap = {}
    for cls in (FeatureCollection, Model):
        rows = db.session.execute(cls.__table__.select()).mappings().all()
        snap[cls.__tablename__] = {
            row["id"]: {
                k: v
                for k, v in dict(row).items()
                if k not in ("setup_id", "updated_at")
            }
            for row in rows
        }
    return snap


def _assert_split(setup, data_splitting_type, training, test, tt_type="automatic"):
    assert setup.data_splitting_type == data_splitting_type
    assert setup.train_test_split_type == tt_type
    if training is None:
        assert not setup.training_patients
    else:
        assert sorted(setup.training_patients) == sorted(training)
    if test is None:
        assert setup.test_patients is None
    else:
        assert sorted(setup.test_patients) == sorted(test)


# ===========================================================================
# Cases
# ===========================================================================


class TestSingleOutcome:
    def test_collection_with_models_of_one_outcome_gets_one_locked_legacy_setup(
        self, db_session
    ):
        e = _extraction()
        o = _outcome()
        c = _collection(e)
        m1 = _model(e, o, c, created_at=_t(1))
        m2 = _model(e, o, c, created_at=_t(2))

        counts = _run()

        assert counts == {
            **ZERO_COUNTS,
            "legacy_setups": 1,
            "collections_assigned": 1,
            "models_assigned": 2,
            "outcomes_locked": 1,
        }
        [setup] = _setups()
        assert setup.kind == "legacy"
        assert setup.user_id == USER
        assert setup.feature_extraction_id == e
        assert setup.label_category_id == o
        assert setup.mixed_splits is False
        assert setup.locked_at is not None
        _assert_split(setup, "traintest", ["P1", "P2", "P3"], ["P4"])
        assert _get("FeatureCollection", c).setup_id == setup.id
        assert _get("Model", m1).setup_id == setup.id
        assert _get("Model", m2).setup_id == setup.id
        assert _get("LabelCategory", o).locked_at is not None

    def test_setup_belongs_to_the_extraction_owner(self, db_session):
        e1 = _extraction(USER)
        e2 = _extraction(OTHER_USER)
        o1 = _outcome(user_id=USER)
        o2 = _outcome(user_id=OTHER_USER)
        _model(e1, o1, _collection(e1), created_at=_t(1))
        _model(e2, o2, _collection(e2), created_at=_t(1), user_id=OTHER_USER)

        counts = _run()

        assert counts["legacy_setups"] == 2
        owners = {s.feature_extraction_id: s.user_id for s in _setups()}
        assert owners == {e1: USER, e2: OTHER_USER}

    def test_same_outcome_on_two_extractions_gives_two_setups(self, db_session):
        e1 = _extraction()
        e2 = _extraction()
        o = _outcome()
        _model(e1, o, _collection(e1), created_at=_t(1))
        _model(e2, o, _collection(e2), created_at=_t(1))

        counts = _run()

        assert counts["legacy_setups"] == 2
        assert counts["outcomes_locked"] == 1
        assert sorted(s.feature_extraction_id for s in _setups()) == sorted([e1, e2])
        assert all(s.label_category_id == o for s in _setups())


class TestCollectionSpanningTwoOutcomes:
    def test_collection_stays_with_newest_model_and_is_copied_for_the_other(
        self, db_session
    ):
        from quantimage2_backend_common.models import FeatureCollection

        e = _extraction()
        o_old = _outcome("Old")
        o_new = _outcome("New")
        c = _collection(e, name="Shared", feature_ids=["CT‑GTV‑x", "3::Age"])
        m_old = _model(e, o_old, c, created_at=_t(1))
        m_old_2 = _model(e, o_old, c, created_at=_t(2))
        m_new = _model(e, o_new, c, created_at=_t(3))

        counts = _run()

        assert counts["legacy_setups"] == 2
        assert counts["collections_copied"] == 1
        assert counts["models_assigned"] == 3
        assert counts["outcomes_locked"] == 2
        assert counts["unassigned_setups"] == 0
        [s_old] = _setups(label_category_id=o_old)
        [s_new] = _setups(label_category_id=o_new)

        # Original collection stays in the setup of its most recent model
        original = _get("FeatureCollection", c)
        assert original.setup_id == s_new.id
        assert _get("Model", m_new).feature_collection_id == c
        assert _get("Model", m_new).setup_id == s_new.id

        # A copy lives in the other setup, and those models were re-pointed
        [copy] = FeatureCollection.query.filter_by(setup_id=s_old.id).all()
        assert copy.id != c
        assert copy.feature_extraction_id == e
        assert copy.feature_ids == ["CT‑GTV‑x", "3::Age"]
        for model_id in (m_old, m_old_2):
            model = _get("Model", model_id)
            assert model.feature_collection_id == copy.id
            assert model.setup_id == s_old.id
            assert model.label_category_id == o_old
        assert FeatureCollection.query.count() == 2


class TestSplits:
    def test_mixed_splits_in_one_outcome_take_most_recent_models_split(
        self, db_session
    ):
        e = _extraction()
        o = _outcome()
        c = _collection(e)
        _model(e, o, c, created_at=_t(1), training=["P1", "P2", "P3"], test=["P4"])
        _model(
            e,
            o,
            c,
            created_at=_t(3),
            train_test_split_type="manual",
            training=["P2", "P1"],
            test=["P4", "P3"],
        )
        # Different collection, same (extraction, outcome): same setup
        _model(
            e,
            o,
            _collection(e, "Other"),
            created_at=_t(2),
            training=["P1"],
            test=["P2"],
        )

        counts = _run()

        assert counts["legacy_setups"] == 1
        assert counts["mixed_split_setups"] == 1
        assert counts["collections_assigned"] == 2
        assert counts["models_assigned"] == 3
        [setup] = _setups()
        assert setup.mixed_splits is True
        _assert_split(setup, "traintest", ["P1", "P2"], ["P3", "P4"], "manual")

    def test_same_split_in_different_patient_order_is_not_mixed(self, db_session):
        e = _extraction()
        o = _outcome()
        c = _collection(e)
        _model(
            e, o, c, created_at=_t(1), training=["P1", "P2", "P3"], test=["P4", "P5"]
        )
        _model(
            e, o, c, created_at=_t(2), training=["P3", "P1", "P2"], test=["P5", "P4"]
        )

        counts = _run()

        assert counts["mixed_split_setups"] == 0
        [setup] = _setups()
        assert setup.mixed_splits is False
        _assert_split(setup, "traintest", ["P1", "P2", "P3"], ["P4", "P5"])

    def test_fulldataset_models_with_different_patients_are_not_mixed(self, db_session):
        e = _extraction()
        o = _outcome()
        c = _collection(e)
        _model(
            e,
            o,
            c,
            created_at=_t(1),
            data_splitting_type="fulldataset",
            training=["P1", "P2"],
            test=None,
        )
        _model(
            e,
            o,
            c,
            created_at=_t(2),
            data_splitting_type="fulldataset",
            training=["P1", "P2", "P3"],
            test=None,
        )

        counts = _run()

        assert counts["mixed_split_setups"] == 0
        [setup] = _setups()
        assert setup.mixed_splits is False
        assert setup.data_splitting_type == "fulldataset"
        assert setup.test_patients is None

    def test_fulldataset_and_traintest_models_in_one_outcome_are_mixed(
        self, db_session
    ):
        e = _extraction()
        o = _outcome()
        c = _collection(e)
        _model(e, o, c, created_at=_t(2), data_splitting_type="fulldataset", test=None)
        _model(e, o, c, created_at=_t(1))

        counts = _run()

        assert counts["mixed_split_setups"] == 1
        [setup] = _setups()
        assert setup.mixed_splits is True
        assert setup.data_splitting_type == "fulldataset"


class TestUnassignedAndAllFeatures:
    def test_collections_without_models_go_to_one_unassigned_setup_per_extraction(
        self, db_session
    ):
        e1 = _extraction()
        e2 = _extraction()
        a = _collection(e1, "A")
        b = _collection(e1, "B")
        c = _collection(e2, "C")

        counts = _run()

        assert counts == {
            **ZERO_COUNTS,
            "unassigned_setups": 2,
            "collections_unassigned": 3,
        }
        unassigned = _setups(kind="unassigned")
        assert len(unassigned) == 2
        by_extraction = {s.feature_extraction_id: s for s in unassigned}
        assert set(by_extraction) == {e1, e2}
        for setup in unassigned:
            assert setup.label_category_id is None
            assert setup.locked_at is None
            assert setup.user_id == USER
        assert _get("FeatureCollection", a).setup_id == by_extraction[e1].id
        assert _get("FeatureCollection", b).setup_id == by_extraction[e1].id
        assert _get("FeatureCollection", c).setup_id == by_extraction[e2].id

    def test_extraction_with_used_and_unused_collections(self, db_session):
        e = _extraction()
        o = _outcome()
        used = _collection(e, "Used")
        unused = _collection(e, "Unused")
        _model(e, o, used, created_at=_t(1))

        counts = _run()

        assert counts["legacy_setups"] == 1
        assert counts["unassigned_setups"] == 1
        assert counts["collections_assigned"] == 1
        assert counts["collections_unassigned"] == 1
        [legacy] = _setups(kind="legacy")
        [unassigned] = _setups(kind="unassigned")
        assert _get("FeatureCollection", used).setup_id == legacy.id
        assert _get("FeatureCollection", unused).setup_id == unassigned.id

    def test_all_features_models_join_the_outcomes_legacy_setup(self, db_session):
        e = _extraction()
        o = _outcome()
        c = _collection(e)
        with_collection = _model(e, o, c, created_at=_t(1))
        all_features = _model(e, o, None, created_at=_t(2))

        counts = _run()

        assert counts["legacy_setups"] == 1
        assert counts["models_assigned"] == 2
        [setup] = _setups()
        assert _get("Model", with_collection).setup_id == setup.id
        assert _get("Model", all_features).setup_id == setup.id
        assert _get("Model", all_features).feature_collection_id is None

    def test_all_features_models_alone_create_a_legacy_setup(self, db_session):
        e = _extraction()
        o = _outcome()
        m = _model(e, o, None, created_at=_t(1))

        counts = _run()

        assert counts == {
            **ZERO_COUNTS,
            "legacy_setups": 1,
            "models_assigned": 1,
            "outcomes_locked": 1,
        }
        [setup] = _setups()
        assert setup.kind == "legacy"
        assert _get("Model", m).setup_id == setup.id


class TestModelsWithoutOutcome:
    """Decision (user-approved): models with a NULL outcome go to their
    extraction's Unassigned setup, and so does their collection when none of
    its models has an outcome."""

    def test_null_outcome_models_and_their_collection_go_to_unassigned(
        self, db_session
    ):
        e = _extraction()
        c = _collection(e, "NoOutcome")
        m_coll = _model(e, None, c, created_at=_t(1))
        m_all = _model(e, None, None, created_at=_t(2))

        counts = _run()

        assert counts["legacy_setups"] == 0
        assert counts["unassigned_setups"] == 1
        assert counts["collections_unassigned"] == 1
        assert counts["outcomes_locked"] == 0
        [setup] = _setups()
        assert setup.kind == "unassigned"
        assert setup.label_category_id is None
        assert setup.locked_at is None
        assert setup.feature_extraction_id == e
        assert _get("FeatureCollection", c).setup_id == setup.id
        assert _get("Model", m_coll).setup_id == setup.id
        assert _get("Model", m_all).setup_id == setup.id
        assert _get("Model", m_coll).feature_collection_id == c

    def test_null_outcome_models_share_the_unassigned_setup_of_unused_collections(
        self, db_session
    ):
        e = _extraction()
        unused = _collection(e, "Unused")
        m = _model(e, None, None, created_at=_t(1))

        counts = _run()

        assert counts["unassigned_setups"] == 1
        assert counts["collections_unassigned"] == 1
        [setup] = _setups()
        assert setup.kind == "unassigned"
        assert _get("FeatureCollection", unused).setup_id == setup.id
        assert _get("Model", m).setup_id == setup.id

    def test_collection_with_an_outcome_model_stays_legacy(self, db_session):
        e = _extraction()
        o = _outcome()
        c = _collection(e, "Both")
        with_outcome = _model(e, o, c, created_at=_t(1))
        without_outcome = _model(e, None, c, created_at=_t(2))

        counts = _run()

        assert counts["legacy_setups"] == 1
        assert counts["unassigned_setups"] == 1
        assert counts["collections_unassigned"] == 0
        [legacy] = _setups(kind="legacy")
        [unassigned] = _setups(kind="unassigned")
        assert legacy.label_category_id == o
        assert _get("FeatureCollection", c).setup_id == legacy.id
        assert _get("Model", with_outcome).setup_id == legacy.id
        assert _get("Model", without_outcome).setup_id == unassigned.id
        assert unassigned.feature_extraction_id == e

    def test_every_model_has_a_setup_and_second_run_is_a_no_op(self, db_session):
        from quantimage2_backend_common.models import Model

        _mixed_fixture()
        e = _extraction()
        o = _outcome("O3")
        c = _collection(e, "NoOutcome")
        _model(e, None, c, created_at=_t(6))
        _model(e, None, None, created_at=_t(7))
        _model(e, o, None, created_at=_t(8))

        _run()
        after_first = _snapshot()

        assert all(m.setup_id is not None for m in Model.query.all())
        assert _run() == ZERO_COUNTS
        assert _snapshot() == after_first

    def test_dry_run_counts_match_real_run_with_null_outcome_models(self, db_session):
        e = _extraction()
        _model(e, None, _collection(e, "NoOutcome"), created_at=_t(1))
        _collection(e, "Unused")
        before = _snapshot()

        dry = _run(dry_run=True)

        assert _snapshot() == before
        assert dry == _run()
        assert dry["unassigned_setups"] == 1
        assert dry["collections_unassigned"] == 2


def _mixed_fixture():
    """A bit of everything, for the global invariants below."""
    e1 = _extraction()
    e2 = _extraction()
    o1 = _outcome("O1")
    o2 = _outcome("O2")
    shared = _collection(e1, "Shared")
    solo = _collection(e1, "Solo")
    _collection(e1, "Unused")
    _collection(e2, "Unused2")
    _model(e1, o1, shared, created_at=_t(1))
    _model(e1, o2, shared, created_at=_t(2))
    _model(e1, o1, solo, created_at=_t(3), training=["P1"], test=["P2"])
    _model(e1, o2, None, created_at=_t(4))
    _model(e2, o1, None, created_at=_t(5), data_splitting_type="fulldataset", test=None)


class TestGlobalInvariants:
    def test_every_model_and_collection_has_a_consistent_setup(self, db_session):
        from quantimage2_backend_common.models import FeatureCollection, Model

        _mixed_fixture()

        _run()

        for model in Model.query.all():
            assert model.setup_id is not None
            setup = _get("AnalysisSetup", model.setup_id)
            assert setup.kind == "legacy"
            assert setup.label_category_id == model.label_category_id
            assert setup.feature_extraction_id == model.feature_extraction_id
            if model.feature_collection_id is not None:
                collection = _get("FeatureCollection", model.feature_collection_id)
                assert collection.setup_id == model.setup_id
        for collection in FeatureCollection.query.all():
            assert collection.setup_id is not None
            setup = _get("AnalysisSetup", collection.setup_id)
            assert setup.feature_extraction_id == collection.feature_extraction_id
        for setup in _setups(kind="legacy"):
            assert _get("LabelCategory", setup.label_category_id).locked_at is not None

    def test_existing_ids_and_old_columns_are_unchanged(self, db_session):
        _mixed_fixture()
        before = _legacy_columns_snapshot()

        _run()

        after = _legacy_columns_snapshot()
        # No collection or model disappeared or got a new id
        assert set(before["feature_collection"]) <= set(after["feature_collection"])
        assert set(before["model"]) == set(after["model"])
        for cid, columns in before["feature_collection"].items():
            assert after["feature_collection"][cid] == columns
        # Models: only feature_collection_id may change (re-pointed to a copy)
        for mid, columns in before["model"].items():
            changed = {k for k in columns if after["model"][mid][k] != columns[k]}
            assert changed <= {"feature_collection_id"}, (mid, changed)

    def test_mixed_fixture_counts(self, db_session):
        _mixed_fixture()

        counts = _run()

        # (e1,o1), (e1,o2), (e2,o1) legacy + unassigned for e1 and e2
        assert counts["legacy_setups"] == 3
        assert counts["unassigned_setups"] == 2
        assert counts["collections_copied"] == 1  # "Shared" copied for O1
        assert counts["collections_unassigned"] == 2
        assert counts["models_assigned"] == 5
        assert counts["outcomes_locked"] == 2
        assert counts["mixed_split_setups"] == 1  # (e1,o1): two splits


class TestIdempotenceAndDryRun:
    def test_second_run_is_a_no_op(self, db_session):
        _mixed_fixture()
        _run()
        after_first = _snapshot()

        counts = _run()

        assert counts == ZERO_COUNTS
        assert _snapshot() == after_first

    def test_run_on_empty_database_does_nothing(self, db_session):
        assert _run() == ZERO_COUNTS
        assert _setups() == []

    def test_dry_run_writes_nothing_and_reports_real_counts(self, db_session):
        _mixed_fixture()
        before = _snapshot()

        dry_counts = _run(dry_run=True)

        assert _snapshot() == before
        assert _setups() == []
        real_counts = _run()
        assert dry_counts == real_counts
        assert real_counts["legacy_setups"] == 3

    def test_new_legacy_rows_after_a_run_are_picked_up_by_the_next_run(
        self, db_session
    ):
        e = _extraction()
        o = _outcome()
        _model(e, o, _collection(e), created_at=_t(1))
        _run()

        e2 = _extraction()
        late = _model(e2, o, None, created_at=_t(2))
        counts = _run()

        assert counts["legacy_setups"] == 1
        assert counts["models_assigned"] == 1
        assert counts["outcomes_locked"] == 0  # already locked by the first run
        assert _get("Model", late).setup_id is not None
