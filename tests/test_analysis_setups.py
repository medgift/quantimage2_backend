"""
Tests for analysis setups (issue #61): an outcome plus a data split, frozen by
an explicit lock, that feature collections and models belong to.

Covers the public contract only:
- the ``analysis_setups`` blueprint (CRUD, lock, copy, delete),
- label-category lock / ownership guards on ``/labels/<id>``,
- collections created in / copied into / filtered by a setup,
- training driven by the setup (labels and split from the DB, not the body),
- compare / compare-data / ROC / prediction plots scoped to one setup,
- optional ``setup_id`` on feature-details, extraction summary and FDR,
- model-level helpers (``AnalysisSetup.split_key``, ``Model(setup_id=...)``,
  ``get_training_id``).

Extraction patients and feature IDs come from Kheops / the features cache in
production; they sit behind ``service.analysis_setups.get_extraction_patients``
and ``service.analysis_setups.get_extraction_feature_ids``, which are mocked
here as the external boundary.

Model classes are imported inside helpers/tests so a missing class fails the
test that needs it rather than the whole module at collection time.
"""

import contextlib
import datetime
import inspect
import json
import uuid
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

USER = "test-user-uuid-1234"
OTHER_USER = "other-user-uuid-5678"
ALBUM = "alb-setups"
OTHER_ALBUM = "alb-other"

SEP = "‑"  # U+2011, FEATURE_ID_SEPARATOR
RAD_MEAN = f"CT{SEP}GTV{SEP}original_firstorder_Mean"
RAD_ENERGY = f"CT{SEP}GTV{SEP}original_firstorder_Energy"
RAD_GLCM = f"PT{SEP}GTV-T{SEP}original_glcm_Contrast"
CLIN_FILE = "3::Age"
CLIN_LEGACY = "Sex"

DIFFERENT_SETUPS_ERROR = "Models belong to different analysis setups"

PATIENTS = [f"P{i}" for i in range(1, 11)]


# ---------------------------------------------------------------------------
# Auth / request helpers
# ---------------------------------------------------------------------------


def _as_user(user=USER):
    """Authenticate the request as ``user`` (validate_decorate decodes the JWT)."""
    return patch(
        "routes.utils.decode_token",
        return_value={
            "sub": user,
            "preferred_username": "testuser",
            "resource_access": {"quantimage2-frontend": {"roles": ["admin"]}},
        },
    )


def _call(client, method, url, body=None, user=USER):
    with _as_user(user):
        kwargs = {}
        if body is not None:
            kwargs = {"data": json.dumps(body), "content_type": "application/json"}
        return getattr(client, method.lower())(url, **kwargs)


def _extraction_boundary(patients_by_extraction=None, features_by_extraction=None):
    """Mock the Kheops/cache boundary of service.analysis_setups.

    Both dicts are keyed by extraction id. The mocked functions accept either an
    extraction object or an id.
    """
    patients_by_extraction = patients_by_extraction or {}
    features_by_extraction = features_by_extraction or {}

    def _id(extraction):
        return getattr(extraction, "id", extraction)

    stack = contextlib.ExitStack()
    stack.enter_context(
        patch(
            "service.analysis_setups.get_extraction_patients",
            side_effect=lambda e: list(patients_by_extraction.get(_id(e), PATIENTS)),
        )
    )
    stack.enter_context(
        patch(
            "service.analysis_setups.get_extraction_feature_ids",
            side_effect=lambda e: list(features_by_extraction.get(_id(e), [])),
        )
    )
    return stack


def _assert_not_found(response):
    """404 with the JSON error body every new route uses (not Flask's HTML)."""
    assert response.status_code == 404
    body = response.get_json(silent=True)
    assert isinstance(body, dict) and body.get("error"), body


def _now():
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def _make_extraction(user_id=USER, album_id=ALBUM, **columns):
    from quantimage2_backend_common.models import FeatureExtraction

    extraction = FeatureExtraction(user_id=user_id, album_id=album_id)
    for key, value in columns.items():
        setattr(extraction, key, value)
    extraction.save_to_db()
    return extraction.id


def _classification_labels(values):
    return {pid: {"Outcome": value} for pid, value in values.items()}


def _make_outcome(
    user_id=USER,
    album_id=ALBUM,
    label_type="Classification",
    name="Recurrence",
    labels=None,
    locked=False,
):
    """Create a LabelCategory with ``labels`` = {patient_id: label_content}."""
    from quantimage2_backend_common.models import Label, LabelCategory, db

    category = LabelCategory(album_id, label_type, name, user_id)
    category.save_to_db()
    if labels is None:
        if label_type == "Classification":
            labels = _classification_labels(
                {pid: str(i % 2) for i, pid in enumerate(PATIENTS)}
            )
        else:
            labels = {
                pid: {"Time": str(10 + i), "Event": str(i % 2)}
                for i, pid in enumerate(PATIENTS)
            }
    for patient_id, content in labels.items():
        db.session.add(Label(category.id, patient_id, content))
    if locked:
        category.locked_at = _now()
    db.session.commit()
    return category.id


def _make_setup(
    extraction_id,
    label_category_id=None,
    *,
    user_id=USER,
    name="Setup",
    kind="standard",
    locked=False,
    mixed_splits=False,
    data_splitting_type="traintest",
    train_test_split_type="automatic",
    training=None,
    test=None,
    created_at=None,
):
    """Insert an analysis_setup row directly (independent of the constructor)."""
    from quantimage2_backend_common.models import AnalysisSetup, db

    now = created_at or _now()
    result = db.session.execute(
        AnalysisSetup.__table__.insert().values(
            created_at=now,
            updated_at=now,
            user_id=user_id,
            feature_extraction_id=extraction_id,
            label_category_id=label_category_id,
            name=name,
            kind=kind,
            mixed_splits=mixed_splits,
            data_splitting_type=data_splitting_type,
            train_test_split_type=train_test_split_type,
            training_patients=training,
            test_patients=test,
            locked_at=_now() if locked else None,
        )
    )
    db.session.commit()
    return result.inserted_primary_key[0]


def _make_locked_setup(extraction_id, label_category_id, **kwargs):
    kwargs.setdefault("training", ["P1", "P2", "P3", "P4", "P5", "P6"])
    kwargs.setdefault("test", ["P7", "P8"])
    return _make_setup(extraction_id, label_category_id, locked=True, **kwargs)


def _make_collection(
    extraction_id, setup_id=None, name="Selection", feature_ids=None, **split
):
    from quantimage2_backend_common.models import FeatureCollection

    collection = FeatureCollection(
        name,
        extraction_id,
        list(feature_ids) if feature_ids is not None else [RAD_MEAN],
        split.get("data_splitting_type"),
        split.get("train_test_split_type"),
        split.get("training_patients"),
        split.get("test_patients"),
    )
    if setup_id is not None:
        collection.setup_id = setup_id
    collection.save_to_db()
    return collection.id


def _make_model(
    *,
    extraction_id,
    label_category_id,
    setup_id=None,
    collection_id=None,
    user_id=USER,
    album_id=ALBUM,
    name="Album_model",
    data_splitting_type="traintest",
    train_test_split_type="automatic",
    training=("P1", "P2", "P3", "P4", "P5", "P6"),
    test=("P7", "P8"),
    model_path=None,
    test_scores_values=None,
    test_predictions=None,
    test_predictions_probabilities=None,
    train_predictions=None,
    train_predictions_probabilities=None,
    training_metrics=None,
    test_metrics=None,
    created_at=None,
):
    """Create a Model row with keyword arguments (``setup_id`` only if given)."""
    from quantimage2_backend_common.models import Model

    kwargs = dict(
        name=name,
        best_algorithm="LogisticRegression",
        data_splitting_type=data_splitting_type,
        train_test_split_type=train_test_split_type,
        training_validation="CV",
        test_validation="Bootstrap" if test else None,
        best_data_normalization="StandardScaler",
        feature_selection=None,
        feature_names=["f1"],
        training_patient_ids=list(training) if training is not None else None,
        test_patient_ids=list(test) if test is not None else None,
        model_path=model_path or f"/tmp/quantimage2-test/models/{uuid.uuid4()}.joblib",
        training_metrics=training_metrics or {"auc": {"mean": 0.7}},
        test_metrics=test_metrics,
        test_predictions=test_predictions,
        test_predictions_probabilities=test_predictions_probabilities,
        train_predictions=train_predictions,
        train_predictions_probabilities=train_predictions_probabilities,
        test_bootstrap_values=None,
        test_scores_values=test_scores_values,
        test_feature_importances=None,
        user_id=user_id,
        album_id=album_id,
        label_category_id=label_category_id,
        feature_extraction_id=extraction_id,
        feature_collection_id=collection_id,
    )
    if setup_id is not None:
        kwargs["setup_id"] = setup_id
    model = Model(**kwargs)
    if created_at is not None:
        model.created_at = created_at
    model.save_to_db()
    return model.id


def _setup_row(setup_id):
    from quantimage2_backend_common.models import AnalysisSetup, db

    db.session.expire_all()
    return db.session.get(AnalysisSetup, setup_id)


def _row(model_cls_name, row_id):
    from quantimage2_backend_common import models
    from quantimage2_backend_common.models import db

    db.session.expire_all()
    return db.session.get(getattr(models, model_cls_name), row_id)


@contextlib.contextmanager
def _foreign_keys_on():
    from quantimage2_backend_common.models import db

    db.session.commit()
    db.session.connection().connection.execute("PRAGMA foreign_keys=ON")
    try:
        yield
    finally:
        db.session.commit()
        db.session.connection().connection.execute("PRAGMA foreign_keys=OFF")


SETUP_JSON_KEYS = {
    "id",
    "created_at",
    "updated_at",
    "user_id",
    "feature_extraction_id",
    "label_category_id",
    "label_category",
    "label_type",
    "name",
    "kind",
    "mixed_splits",
    "data_splitting_type",
    "train_test_split_type",
    "training_patients",
    "test_patients",
    "locked_at",
    "copied_from_setup_id",
    "n_collections",
    "n_models",
}


# ===========================================================================
# Model-level helpers
# ===========================================================================


class TestSplitKey:
    def test_fulldataset_key_ignores_patient_lists(self):
        from quantimage2_backend_common.models import AnalysisSetup

        assert tuple(AnalysisSetup.split_key("fulldataset", ["P2", "P1"], None)) == (
            "fulldataset",
        )
        assert AnalysisSetup.split_key(
            "fulldataset", ["P1"], None
        ) == AnalysisSetup.split_key("fulldataset", ["P1", "P2", "P3"], None)

    def test_traintest_key_sorts_both_lists(self):
        from quantimage2_backend_common.models import AnalysisSetup

        key = AnalysisSetup.split_key("traintest", ["P3", "P1", "P2"], ["P5", "P4"])
        assert len(key) == 3
        assert key[0] == "traintest"
        assert list(key[1]) == ["P1", "P2", "P3"]
        assert list(key[2]) == ["P4", "P5"]

    def test_traintest_key_is_order_insensitive(self):
        from quantimage2_backend_common.models import AnalysisSetup

        assert AnalysisSetup.split_key(
            "traintest", ["P2", "P1"], ["P4", "P3"]
        ) == AnalysisSetup.split_key("traintest", ["P1", "P2"], ["P3", "P4"])

    def test_traintest_keys_differ_when_a_patient_moves_between_lists(self):
        from quantimage2_backend_common.models import AnalysisSetup

        assert AnalysisSetup.split_key(
            "traintest", ["P1", "P2"], ["P3"]
        ) != AnalysisSetup.split_key("traintest", ["P1"], ["P2", "P3"])

    def test_traintest_and_fulldataset_keys_differ(self):
        from quantimage2_backend_common.models import AnalysisSetup

        assert AnalysisSetup.split_key(
            "traintest", ["P1", "P2"], ["P3"]
        ) != AnalysisSetup.split_key("fulldataset", ["P1", "P2", "P3"], None)


class TestModelRows:
    def test_model_constructor_accepts_setup_id_keyword_and_persists_it(
        self, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)

        model_id = _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=setup_id,
        )

        assert _row("Model", model_id).setup_id == setup_id

    def test_model_constructor_setup_id_defaults_to_none(self, db_session):
        from quantimage2_backend_common.models import Model

        params = inspect.signature(Model.__init__).parameters
        assert "setup_id" in params
        assert params["setup_id"].default is None

    def test_model_json_includes_setup_id_and_label_category_id(self, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        model_id = _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=setup_id,
        )

        data = _row("Model", model_id).to_dict()

        assert data["setup_id"] == setup_id
        assert data["label_category_id"] == outcome_id
        assert data["label_category"] == "Recurrence"
        assert data["type"] == "Classification"

    def test_model_json_with_null_label_category_does_not_crash(self, db_session):
        from quantimage2_backend_common.utils import format_model

        extraction_id = _make_extraction()
        model_id = _make_model(extraction_id=extraction_id, label_category_id=None)

        data = format_model(_row("Model", model_id))

        assert data["label_category_id"] is None
        assert data["label_category"] is None
        assert data["setup_id"] is None

    def test_label_category_has_locked_at_defaulting_to_none(self, db_session):
        outcome_id = _make_outcome()
        category = _row("LabelCategory", outcome_id)
        assert hasattr(category, "locked_at")
        assert category.locked_at is None

    def test_collection_json_includes_setup_id(self, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        collection_id = _make_collection(extraction_id, setup_id)

        assert _row("FeatureCollection", collection_id).to_dict()["setup_id"] == (
            setup_id
        )

    def test_setup_to_dict_has_exactly_the_contract_keys(self, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id, name="R 80/20")

        data = _setup_row(setup_id).to_dict()

        assert set(data) == SETUP_JSON_KEYS
        assert data["label_category"] == "Recurrence"
        assert data["label_type"] == "Classification"
        assert data["name"] == "R 80/20"


class TestGetTrainingId:
    def test_without_setup_keeps_old_format(self):
        from quantimage2_backend_common.utils import get_training_id

        assert get_training_id(7) == "train_7"
        assert get_training_id(7, 3) == "train_7_3"
        assert get_training_id(7, None) == "train_7"

    def test_with_setup_and_no_collection(self):
        from quantimage2_backend_common.utils import get_training_id

        assert get_training_id(7, None, 5) == "train_7_s5"
        assert get_training_id(7, setup_id=5) == "train_7_s5"

    def test_with_setup_and_collection(self):
        from quantimage2_backend_common.utils import get_training_id

        assert get_training_id(7, 3, 5) == "train_7_s5_3"
        assert get_training_id(7, collection_id=3, setup_id=5) == "train_7_s5_3"

    def test_same_collection_in_two_setups_gives_two_training_ids(self):
        from quantimage2_backend_common.utils import get_training_id

        assert get_training_id(7, 3, 5) != get_training_id(7, 3, 6)


# ===========================================================================
# Setup routes
# ===========================================================================


class TestCreateSetup:
    def test_create_setup_starts_as_unlocked_draft_with_default_split(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(name="Recurrence")

        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "Recurrence 80/20", "label_category_id": outcome_id},
        )

        assert response.status_code == 201
        data = response.get_json()
        assert set(data) == SETUP_JSON_KEYS
        assert isinstance(data["id"], int)
        assert data["name"] == "Recurrence 80/20"
        assert data["user_id"] == USER
        assert data["feature_extraction_id"] == extraction_id
        assert data["label_category_id"] == outcome_id
        assert data["label_category"] == "Recurrence"
        assert data["label_type"] == "Classification"
        assert data["kind"] == "standard"
        assert data["mixed_splits"] is False
        assert data["data_splitting_type"] == "traintest"
        assert data["train_test_split_type"] == "automatic"
        # "empty patient lists" (contract does not say [] vs null)
        assert data["training_patients"] in ([], None)
        assert data["test_patients"] in ([], None)
        assert data["locked_at"] is None
        assert data["copied_from_setup_id"] is None
        assert data["n_collections"] == 0
        assert data["n_models"] == 0

        row = _setup_row(data["id"])
        assert row is not None
        assert row.locked_at is None
        assert row.user_id == USER

    def test_create_setup_does_not_lock_the_outcome(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()

        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "S", "label_category_id": outcome_id},
        )

        assert response.status_code == 201
        assert _row("LabelCategory", outcome_id).locked_at is None

    def test_missing_name_is_400(self, client, db_session):
        from quantimage2_backend_common.models import AnalysisSetup

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()

        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"label_category_id": outcome_id},
        )

        assert response.status_code == 400
        assert "error" in response.get_json()
        assert AnalysisSetup.query.count() == 0

    def test_other_users_extraction_is_404(self, client, db_session):
        from quantimage2_backend_common.models import AnalysisSetup

        extraction_id = _make_extraction(user_id=OTHER_USER)
        outcome_id = _make_outcome()

        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "S", "label_category_id": outcome_id},
        )

        _assert_not_found(response)
        assert AnalysisSetup.query.count() == 0

    def test_unknown_extraction_is_404(self, client, db_session):
        outcome_id = _make_outcome()

        response = _call(
            client,
            "POST",
            "/analysis-setups/extraction/9999",
            {"name": "S", "label_category_id": outcome_id},
        )

        _assert_not_found(response)
        assert response.get_json()["error"]

    @pytest.mark.parametrize(
        "outcome_owner, outcome_album",
        [(OTHER_USER, ALBUM), (USER, OTHER_ALBUM)],
        ids=["other-user", "other-album"],
    )
    def test_outcome_of_other_user_or_album_is_404(
        self, client, db_session, outcome_owner, outcome_album
    ):
        from quantimage2_backend_common.models import AnalysisSetup

        extraction_id = _make_extraction()
        outcome_id = _make_outcome(user_id=outcome_owner, album_id=outcome_album)

        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "S", "label_category_id": outcome_id},
        )

        _assert_not_found(response)
        assert AnalysisSetup.query.count() == 0

    def test_unknown_outcome_is_404(self, client, db_session):
        extraction_id = _make_extraction()

        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "S", "label_category_id": 9999},
        )

        _assert_not_found(response)
        assert response.get_json()["error"]

    def test_request_without_token_is_rejected(self, app, db_session):
        extraction_id = _make_extraction()
        with app.test_client() as anonymous:
            response = anonymous.get(f"/analysis-setups/extraction/{extraction_id}")
        assert response.status_code == 401


class TestListAndGetSetups:
    def test_list_by_extraction_returns_only_that_extractions_setups(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        other_extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        a = _make_setup(extraction_id, outcome_id, name="A")
        b = _make_setup(extraction_id, outcome_id, name="B")
        _make_setup(other_extraction_id, outcome_id, name="C")

        response = _call(client, "GET", f"/analysis-setups/extraction/{extraction_id}")

        assert response.status_code == 200
        data = response.get_json()
        assert sorted(s["id"] for s in data) == sorted([a, b])
        assert all(set(s) == SETUP_JSON_KEYS for s in data)

    def test_list_by_other_users_extraction_is_404(self, client, db_session):
        extraction_id = _make_extraction(user_id=OTHER_USER)
        _make_setup(extraction_id, user_id=OTHER_USER)

        response = _call(client, "GET", f"/analysis-setups/extraction/{extraction_id}")

        _assert_not_found(response)

    def test_list_by_album_returns_users_setups_of_all_extractions_newest_first(
        self, client, db_session
    ):
        e1 = _make_extraction()
        e2 = _make_extraction()
        e_other_album = _make_extraction(album_id=OTHER_ALBUM)
        e_other_user = _make_extraction(user_id=OTHER_USER)
        outcome_id = _make_outcome()
        base = datetime.datetime(2026, 1, 1, 12, 0, 0)
        oldest = _make_setup(e1, outcome_id, created_at=base)
        newest = _make_setup(e1, outcome_id, created_at=base + datetime.timedelta(2))
        middle = _make_setup(e2, outcome_id, created_at=base + datetime.timedelta(1))
        _make_setup(e_other_album, outcome_id, created_at=base)
        _make_setup(e_other_user, user_id=OTHER_USER, created_at=base)

        response = _call(client, "GET", f"/analysis-setups/album/{ALBUM}")

        assert response.status_code == 200
        assert [s["id"] for s in response.get_json()] == [newest, middle, oldest]

    def test_list_by_album_without_setups_is_empty_list(self, client, db_session):
        response = _call(client, "GET", f"/analysis-setups/album/{ALBUM}")

        assert response.status_code == 200
        assert response.get_json() == []

    def test_get_setup_returns_contract_json_with_counts(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(
            extraction_id,
            outcome_id,
            name="Locked",
            training=["P1", "P2", "P3"],
            test=["P4"],
        )
        c1 = _make_collection(extraction_id, setup_id, name="C1")
        _make_collection(extraction_id, setup_id, name="C2")
        _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=setup_id,
            collection_id=c1,
        )
        _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=setup_id,
        )
        # Rows of another setup must not be counted
        other_setup = _make_locked_setup(extraction_id, outcome_id)
        _make_collection(extraction_id, other_setup, name="C3")

        response = _call(client, "GET", f"/analysis-setups/{setup_id}")

        assert response.status_code == 200
        data = response.get_json()
        assert set(data) == SETUP_JSON_KEYS
        assert data["id"] == setup_id
        assert data["name"] == "Locked"
        assert data["locked_at"] is not None
        assert data["training_patients"] == ["P1", "P2", "P3"]
        assert data["test_patients"] == ["P4"]
        assert data["n_collections"] == 2
        assert data["n_models"] == 2

    def test_get_other_users_setup_is_404(self, client, db_session):
        extraction_id = _make_extraction(user_id=OTHER_USER)
        setup_id = _make_setup(extraction_id, user_id=OTHER_USER)

        response = _call(client, "GET", f"/analysis-setups/{setup_id}")

        _assert_not_found(response)
        assert "error" in response.get_json()

    def test_get_unknown_setup_is_404(self, client, db_session):
        response = _call(client, "GET", "/analysis-setups/9999")
        _assert_not_found(response)
        assert response.get_json()["error"]


class TestEverySetupEndpointHidesOtherUsersSetups:
    @pytest.mark.parametrize(
        "method, suffix, body",
        [
            ("GET", "", None),
            ("PATCH", "", {"name": "Hijacked"}),
            ("POST", "/lock", None),
            ("POST", "/copy", {"feature_extraction_id": None}),
            ("DELETE", "", None),
        ],
        ids=["get", "patch", "lock", "copy", "delete"],
    )
    def test_other_users_setup_is_404_and_untouched(
        self, client, db_session, method, suffix, body
    ):
        extraction_id = _make_extraction(user_id=OTHER_USER)
        outcome_id = _make_outcome(user_id=OTHER_USER)
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            user_id=OTHER_USER,
            name="Theirs",
            training=["P1", "P2"],
            test=["P3"],
        )
        if body is not None and "feature_extraction_id" in body:
            body = {"feature_extraction_id": extraction_id}

        with _extraction_boundary():
            response = _call(
                client, method, f"/analysis-setups/{setup_id}{suffix}", body
            )

        _assert_not_found(response)
        row = _setup_row(setup_id)
        assert row is not None
        assert row.name == "Theirs"
        assert row.locked_at is None


class TestPatchSetup:
    def test_draft_accepts_every_editable_field(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(name="First")
        other_outcome_id = _make_outcome(name="Second", label_type="Survival")
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {
                "name": "Renamed",
                "label_category_id": other_outcome_id,
                "data_splitting_type": "traintest",
                "train_test_split_type": "manual",
                "training_patients": ["P1", "P2", "P3"],
                "test_patients": ["P4", "P5"],
            },
        )

        assert response.status_code == 200
        data = response.get_json()
        assert data["name"] == "Renamed"
        assert data["label_category_id"] == other_outcome_id
        assert data["label_category"] == "Second"
        assert data["label_type"] == "Survival"
        assert data["train_test_split_type"] == "manual"
        assert data["training_patients"] == ["P1", "P2", "P3"]
        assert data["test_patients"] == ["P4", "P5"]
        row = _setup_row(setup_id)
        assert row.name == "Renamed"
        assert row.label_category_id == other_outcome_id
        assert row.train_test_split_type == "manual"
        assert row.training_patients == ["P1", "P2", "P3"]
        assert row.test_patients == ["P4", "P5"]
        assert row.locked_at is None

    def test_draft_can_switch_to_fulldataset(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"data_splitting_type": "fulldataset"},
        )

        assert response.status_code == 200
        assert _setup_row(setup_id).data_splitting_type == "fulldataset"

    def test_unknown_key_is_400_and_nothing_changes(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id, name="Original")

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"name": "Changed", "locked_at": "2026-01-01T00:00:00"},
        )

        assert response.status_code == 400
        assert "error" in response.get_json()
        row = _setup_row(setup_id)
        assert row.name == "Original"
        assert row.locked_at is None

    @pytest.mark.parametrize("key", ["kind", "user_id", "feature_extraction_id"])
    def test_protected_columns_are_unknown_keys(self, client, db_session, key):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)
        before = _setup_row(setup_id)
        before_value = getattr(before, key)

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {key: "legacy" if key == "kind" else OTHER_USER},
        )

        assert response.status_code == 400
        assert getattr(_setup_row(setup_id), key) == before_value

    @pytest.mark.parametrize(
        "key, value",
        [
            ("data_splitting_type", "trainTestSplit"),
            ("data_splitting_type", ""),
            ("train_test_split_type", "random"),
        ],
    )
    def test_invalid_enum_is_400(self, client, db_session, key, value):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(client, "PATCH", f"/analysis-setups/{setup_id}", {key: value})

        assert response.status_code == 400
        row = _setup_row(setup_id)
        assert row.data_splitting_type == "traintest"
        assert row.train_test_split_type == "automatic"

    def test_locked_setup_can_be_renamed(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id, name="Old")

        response = _call(
            client, "PATCH", f"/analysis-setups/{setup_id}", {"name": "New"}
        )

        assert response.status_code == 200
        assert response.get_json()["name"] == "New"
        assert _setup_row(setup_id).name == "New"
        assert _setup_row(setup_id).locked_at is not None

    @pytest.mark.parametrize(
        "body",
        [
            {"label_category_id": "OTHER"},
            {"data_splitting_type": "fulldataset"},
            {"train_test_split_type": "manual"},
            {"training_patients": ["P1"]},
            {"test_patients": ["P9"]},
            {"name": "Allowed", "training_patients": ["P1"]},
        ],
        ids=[
            "outcome",
            "splitting",
            "split-type",
            "training",
            "test",
            "name-plus-training",
        ],
    )
    def test_locked_setup_rejects_non_name_fields_with_409(
        self, client, db_session, body
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        other_outcome_id = _make_outcome(name="Other")
        setup_id = _make_locked_setup(
            extraction_id, outcome_id, name="Keep", training=["P1", "P2"], test=["P3"]
        )
        if body.get("label_category_id") == "OTHER":
            body = {"label_category_id": other_outcome_id}

        response = _call(client, "PATCH", f"/analysis-setups/{setup_id}", body)

        assert response.status_code == 409
        row = _setup_row(setup_id)
        assert row.name == "Keep"
        assert row.label_category_id == outcome_id
        assert row.data_splitting_type == "traintest"
        assert row.train_test_split_type == "automatic"
        assert row.training_patients == ["P1", "P2"]
        assert row.test_patients == ["P3"]

    def test_unassigned_setup_rejects_split_edits_with_409(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, None, kind="unassigned")

        for body in (
            {"label_category_id": outcome_id},
            {"training_patients": ["P1"]},
            {"data_splitting_type": "fulldataset"},
        ):
            response = _call(client, "PATCH", f"/analysis-setups/{setup_id}", body)
            assert response.status_code == 409, body

        row = _setup_row(setup_id)
        assert row.label_category_id is None
        assert row.data_splitting_type == "traintest"

    def test_patch_outcome_to_other_users_outcome_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        foreign_outcome_id = _make_outcome(user_id=OTHER_USER)
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"label_category_id": foreign_outcome_id},
        )

        _assert_not_found(response)
        assert _setup_row(setup_id).label_category_id == outcome_id


class TestLockSetup:
    def _lock(self, client, setup_id, patients_by_extraction=None, user=USER):
        row = _setup_row(setup_id)
        if row is not None:
            self._before = getattr(self, "_before", {})
            self._before[setup_id] = (row.training_patients, row.test_patients)
        with _extraction_boundary(patients_by_extraction):
            return _call(client, "POST", f"/analysis-setups/{setup_id}/lock", user=user)

    def test_lock_traintest_sets_locked_at_on_setup_and_outcome(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3", "P4"],
            test=["P5", "P6"],
        )

        response = self._lock(client, setup_id)

        assert response.status_code == 200
        data = response.get_json()
        assert SETUP_JSON_KEYS <= set(data)
        assert data["id"] == setup_id
        assert data["locked_at"] is not None
        assert data["removed_unlabelled_patients"] == 0
        assert data["training_patients"] == ["P1", "P2", "P3", "P4"]
        assert data["test_patients"] == ["P5", "P6"]
        assert _setup_row(setup_id).locked_at is not None
        assert _row("LabelCategory", outcome_id).locked_at is not None

    def test_lock_removes_patients_without_a_complete_classification_label(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": "0"},
                "P3": {"Outcome": "1"},
                "P4": {"Outcome": ""},  # empty
                "P5": {"Outcome": "Undefined"},  # placeholder
                # P6: no Label row at all
                "P7": {"Outcome": "0"},
                "P8": {"Outcome": None},  # null
                "P9": {},  # outcome field missing
                "P10": {"Outcome": "1"},
            }
        )
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3", "P4", "P5", "P6"],
            test=["P7", "P8", "P9", "P10"],
        )

        response = self._lock(client, setup_id)

        assert response.status_code == 200
        data = response.get_json()
        assert data["removed_unlabelled_patients"] == 5
        assert sorted(data["training_patients"]) == ["P1", "P2", "P3"]
        assert sorted(data["test_patients"]) == ["P10", "P7"]
        row = _setup_row(setup_id)
        assert row.locked_at is not None
        assert sorted(row.training_patients) == ["P1", "P2", "P3"]
        assert sorted(row.test_patients) == ["P10", "P7"]

    def test_lock_survival_requires_both_time_and_event(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            label_type="Survival",
            labels={
                "P1": {"Time": "10", "Event": "1"},
                "P2": {"Time": "12", "Event": "0"},
                "P3": {"Time": "15", "Event": "Undefined"},
                "P4": {"Event": "1"},  # Time missing
                "P5": {"Time": "", "Event": "1"},
                "P6": {"Time": "20", "Event": "1"},
                "P7": {"Time": "22", "Event": None},
            },
        )
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3", "P4", "P5"],
            test=["P6", "P7"],
        )

        response = self._lock(client, setup_id)

        assert response.status_code == 200
        data = response.get_json()
        assert data["removed_unlabelled_patients"] == 4
        assert sorted(data["training_patients"]) == ["P1", "P2"]
        assert data["test_patients"] == ["P6"]

    def _assert_lock_rejected(self, response, setup_id, outcome_id=None):
        assert response.status_code == 400
        data = response.get_json()
        assert isinstance(data["error"], str) and data["error"]
        assert isinstance(data["details"], list) and len(data["details"]) >= 1
        row = _setup_row(setup_id)
        assert row.locked_at is None
        # A rejected lock persists nothing: stored lists are unchanged
        assert (row.training_patients, row.test_patients) == self._before[setup_id]
        if outcome_id is not None:
            assert _row("LabelCategory", outcome_id).locked_at is None

    def test_lock_without_outcome_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_setup(extraction_id, None, training=["P1"], test=["P2"])

        self._assert_lock_rejected(self._lock(client, setup_id), setup_id)

    def test_lock_with_empty_test_list_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(
            extraction_id, outcome_id, training=["P1", "P2", "P3"], test=[]
        )

        self._assert_lock_rejected(self._lock(client, setup_id), setup_id, outcome_id)

    def test_lock_with_empty_training_list_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id, training=[], test=["P1"])

        self._assert_lock_rejected(self._lock(client, setup_id), setup_id, outcome_id)

    def test_lock_of_fresh_draft_with_no_patients_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        self._assert_lock_rejected(self._lock(client, setup_id), setup_id, outcome_id)

    def test_lock_with_test_list_empty_after_removing_unlabelled_is_400(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": "0"},
                "P3": {"Outcome": "Undefined"},
            }
        )
        setup_id = _make_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )

        self._assert_lock_rejected(self._lock(client, setup_id), setup_id, outcome_id)

    def test_lock_with_overlapping_lists_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3"],
            test=["P3", "P4"],
        )

        self._assert_lock_rejected(self._lock(client, setup_id), setup_id, outcome_id)

    def test_lock_already_locked_is_409(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        locked_at = _setup_row(setup_id).locked_at

        response = self._lock(client, setup_id)

        assert response.status_code == 409
        assert _setup_row(setup_id).locked_at == locked_at

    def test_lock_unassigned_is_409(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_setup(extraction_id, None, kind="unassigned")

        response = self._lock(client, setup_id)

        assert response.status_code == 409
        assert _setup_row(setup_id).locked_at is None

    def test_lock_unknown_setup_is_404(self, client, db_session):
        response = self._lock(client, 9999)
        _assert_not_found(response)
        assert response.get_json()["error"]

    def test_lock_fulldataset_uses_labelled_patients_present_in_extraction(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": "0"},
                "P3": {"Outcome": ""},  # unlabelled
                "P4": {"Outcome": "1"},  # labelled but not in the extraction
                "P5": {"Outcome": "0"},
                "P6": {"Outcome": "Undefined"},
            }
        )
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            data_splitting_type="fulldataset",
            # Whatever the client stored is irrelevant
            training=["P9", "P1"],
            test=["P2"],
        )

        response = self._lock(
            client,
            setup_id,
            {extraction_id: ["P1", "P2", "P3", "P5", "P6", "P7"]},
        )

        assert response.status_code == 200
        data = response.get_json()
        assert sorted(data["training_patients"]) == ["P1", "P2", "P5"]
        assert data["test_patients"] is None
        assert data["removed_unlabelled_patients"] == 0
        assert data["locked_at"] is not None
        row = _setup_row(setup_id)
        assert sorted(row.training_patients) == ["P1", "P2", "P5"]
        assert row.test_patients is None
        assert _row("LabelCategory", outcome_id).locked_at is not None

    def test_lock_fulldataset_without_any_labelled_patient_in_extraction_is_400(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={"P1": {"Outcome": "1"}, "P2": {"Outcome": "Undefined"}}
        )
        setup_id = _make_setup(
            extraction_id, outcome_id, data_splitting_type="fulldataset"
        )

        response = self._lock(client, setup_id, {extraction_id: ["P2", "P3"]})

        self._assert_lock_rejected(response, setup_id, outcome_id)

    def test_locking_a_second_setup_on_a_locked_outcome_is_allowed(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(locked=True)
        setup_id = _make_setup(
            extraction_id, outcome_id, training=["P1", "P2", "P3"], test=["P4"]
        )

        response = self._lock(client, setup_id)

        assert response.status_code == 200
        assert _setup_row(setup_id).locked_at is not None


class TestCopySetup:
    def _copy(self, client, setup_id, body, patients=None, features=None, user=USER):
        with _extraction_boundary(patients, features):
            return _call(
                client, "POST", f"/analysis-setups/{setup_id}/copy", body, user=user
            )

    def test_copy_to_other_extraction_restricts_split_and_reports_counts(
        self, client, db_session
    ):
        source_extraction = _make_extraction()
        target_extraction = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(
            source_extraction,
            outcome_id,
            name="Source",
            train_test_split_type="manual",
            training=["P1", "P2", "P3", "P4"],
            test=["P5", "P6"],
        )
        _make_model(
            extraction_id=source_extraction,
            label_category_id=outcome_id,
            setup_id=source,
        )

        response = self._copy(
            client,
            source,
            {"feature_extraction_id": target_extraction, "name": "Copied"},
            patients={target_extraction: ["P1", "P2", "P3", "P5", "P7", "P8"]},
        )

        assert response.status_code == 201
        data = response.get_json()
        assert data["dropped_patients"] == 2  # P4, P6
        assert data["new_patients"] == 2  # P7, P8
        assert data["collections"] == []
        assert data["dropped_features"] == 0
        setup = data["setup"]
        assert set(setup) == SETUP_JSON_KEYS
        assert setup["id"] != source
        assert setup["name"] == "Copied"
        assert setup["kind"] == "standard"
        assert setup["locked_at"] is None
        assert setup["feature_extraction_id"] == target_extraction
        assert setup["label_category_id"] == outcome_id
        assert setup["data_splitting_type"] == "traintest"
        assert setup["train_test_split_type"] == "manual"
        assert sorted(setup["training_patients"]) == ["P1", "P2", "P3"]
        assert setup["test_patients"] == ["P5"]
        assert setup["copied_from_setup_id"] == source
        assert setup["n_collections"] == 0
        assert setup["n_models"] == 0

        # Source untouched
        src = _setup_row(source)
        assert src.training_patients == ["P1", "P2", "P3", "P4"]
        assert src.test_patients == ["P5", "P6"]
        assert src.locked_at is not None

    def test_copy_without_name_gets_a_non_empty_name(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(extraction_id, outcome_id, name="Source")

        response = self._copy(client, source, {"feature_extraction_id": extraction_id})

        assert response.status_code == 201
        name = response.get_json()["setup"]["name"]
        assert isinstance(name, str) and name.strip()

    def test_copy_into_same_extraction_keeps_full_split(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(
            extraction_id, outcome_id, training=["P1", "P2", "P3"], test=["P4"]
        )

        response = self._copy(
            client,
            source,
            {"feature_extraction_id": extraction_id},
            patients={extraction_id: ["P1", "P2", "P3", "P4"]},
        )

        assert response.status_code == 201
        data = response.get_json()
        assert data["dropped_patients"] == 0
        assert data["new_patients"] == 0
        assert sorted(data["setup"]["training_patients"]) == ["P1", "P2", "P3"]
        assert data["setup"]["test_patients"] == ["P4"]
        assert data["setup"]["locked_at"] is None

    def test_copy_with_collections_restricts_features_and_keeps_clinical(
        self, client, db_session
    ):
        from quantimage2_backend_common.models import FeatureCollection, Model

        source_extraction = _make_extraction()
        target_extraction = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(source_extraction, outcome_id)
        c1 = _make_collection(
            source_extraction,
            source,
            name="Mixed",
            feature_ids=[RAD_MEAN, RAD_ENERGY, CLIN_FILE, CLIN_LEGACY],
        )
        _make_collection(
            source_extraction, source, name="PET", feature_ids=[RAD_GLCM, RAD_MEAN]
        )
        _make_model(
            extraction_id=source_extraction,
            label_category_id=outcome_id,
            setup_id=source,
            collection_id=c1,
        )

        response = self._copy(
            client,
            source,
            {"feature_extraction_id": target_extraction, "include_collections": True},
            features={target_extraction: [RAD_MEAN]},
        )

        assert response.status_code == 201
        data = response.get_json()
        # RAD_ENERGY from "Mixed", RAD_GLCM from "PET"
        assert data["dropped_features"] == 2
        assert len(data["collections"]) == 2
        new_setup_id = data["setup"]["id"]
        assert data["setup"]["n_collections"] == 2
        assert data["setup"]["n_models"] == 0

        copied = FeatureCollection.query.filter_by(setup_id=new_setup_id).all()
        assert len(copied) == 2
        assert all(c.feature_extraction_id == target_extraction for c in copied)
        feature_sets = sorted(sorted(c.feature_ids) for c in copied)
        assert feature_sets == sorted(
            [sorted([RAD_MEAN, CLIN_FILE, CLIN_LEGACY]), [RAD_MEAN]]
        )
        # Copies keep the source collection names and take the new setup's split
        assert sorted(c.name for c in copied) == ["Mixed", "PET"]
        new_setup = _setup_row(new_setup_id)
        for c in copied:
            assert c.data_splitting_type == new_setup.data_splitting_type
            assert c.train_test_split_type == new_setup.train_test_split_type
            assert c.training_patients == new_setup.training_patients
            assert c.test_patients == new_setup.test_patients
        # Models are never copied
        assert Model.query.filter_by(setup_id=new_setup_id).count() == 0
        # Source collections untouched
        assert sorted(_row("FeatureCollection", c1).feature_ids) == sorted(
            [RAD_MEAN, RAD_ENERGY, CLIN_FILE, CLIN_LEGACY]
        )
        assert FeatureCollection.query.filter_by(setup_id=source).count() == 2

    def test_copy_without_include_collections_copies_no_collections(
        self, client, db_session
    ):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(extraction_id, outcome_id)
        _make_collection(extraction_id, source)

        response = self._copy(
            client,
            source,
            {"feature_extraction_id": extraction_id},
            features={extraction_id: [RAD_MEAN]},
        )

        assert response.status_code == 201
        new_id = response.get_json()["setup"]["id"]
        assert FeatureCollection.query.filter_by(setup_id=new_id).count() == 0

    def test_copy_to_extraction_in_another_album_is_400(self, client, db_session):
        from quantimage2_backend_common.models import AnalysisSetup

        extraction_id = _make_extraction()
        other_album_extraction = _make_extraction(album_id=OTHER_ALBUM)
        outcome_id = _make_outcome()
        source = _make_locked_setup(extraction_id, outcome_id)

        response = self._copy(
            client, source, {"feature_extraction_id": other_album_extraction}
        )

        assert response.status_code == 400
        assert AnalysisSetup.query.count() == 1

    def test_copy_to_other_users_extraction_is_404(self, client, db_session):
        from quantimage2_backend_common.models import AnalysisSetup

        extraction_id = _make_extraction()
        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        outcome_id = _make_outcome()
        source = _make_locked_setup(extraction_id, outcome_id)

        response = self._copy(
            client, source, {"feature_extraction_id": foreign_extraction}
        )

        _assert_not_found(response)
        assert AnalysisSetup.query.count() == 1

    def test_copy_to_unknown_extraction_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(extraction_id, outcome_id)

        response = self._copy(client, source, {"feature_extraction_id": 9999})

        _assert_not_found(response)

    def test_copy_unassigned_setup_is_409(self, client, db_session):
        from quantimage2_backend_common.models import AnalysisSetup

        extraction_id = _make_extraction()
        source = _make_setup(extraction_id, None, kind="unassigned")

        response = self._copy(client, source, {"feature_extraction_id": extraction_id})

        assert response.status_code == 409
        assert AnalysisSetup.query.count() == 1


class TestDeleteSetup:
    def test_delete_removes_collections_models_and_model_files(
        self, client, db_session, tmp_path
    ):
        from quantimage2_backend_common.models import (
            AnalysisSetup,
            FeatureCollection,
            LabelCategory,
            Model,
        )

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        keep_setup = _make_locked_setup(extraction_id, outcome_id)

        files = [tmp_path / f"m{i}.joblib" for i in range(4)]
        for f in files:
            f.write_bytes(b"model")

        c1 = _make_collection(extraction_id, setup_id, name="C1")
        c2 = _make_collection(extraction_id, setup_id, name="C2")
        kept_collection = _make_collection(extraction_id, keep_setup, name="Keep")
        m_ids = [
            _make_model(
                extraction_id=extraction_id,
                label_category_id=outcome_id,
                setup_id=setup_id,
                collection_id=c1,
                model_path=str(files[0]),
            ),
            _make_model(
                extraction_id=extraction_id,
                label_category_id=outcome_id,
                setup_id=setup_id,
                collection_id=c2,
                model_path=str(files[1]),
            ),
            # "All features" model (no collection)
            _make_model(
                extraction_id=extraction_id,
                label_category_id=outcome_id,
                setup_id=setup_id,
                model_path=str(files[2]),
            ),
        ]
        kept_model = _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=keep_setup,
            collection_id=kept_collection,
            model_path=str(files[3]),
        )

        with _foreign_keys_on():
            response = _call(client, "DELETE", f"/analysis-setups/{setup_id}")

        assert response.status_code == 200
        assert response.get_json() == {"deleted": {"collections": 2, "models": 3}}
        assert _setup_row(setup_id) is None
        assert (
            FeatureCollection.query.filter(FeatureCollection.id.in_([c1, c2])).count()
            == 0
        )
        assert Model.query.filter(Model.id.in_(m_ids)).count() == 0
        assert not files[0].exists()
        assert not files[1].exists()
        assert not files[2].exists()

        # Other setup, its rows and file, and the outcome survive
        assert _setup_row(keep_setup) is not None
        assert _row("FeatureCollection", kept_collection) is not None
        assert _row("Model", kept_model) is not None
        assert files[3].exists()
        assert LabelCategory.query.filter_by(id=outcome_id).count() == 1
        assert AnalysisSetup.query.count() == 1

    def test_delete_tolerates_missing_model_file(self, client, db_session, tmp_path):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=setup_id,
            model_path=str(tmp_path / "already-gone.joblib"),
        )

        with _foreign_keys_on():
            response = _call(client, "DELETE", f"/analysis-setups/{setup_id}")

        assert response.status_code == 200
        assert response.get_json() == {"deleted": {"collections": 0, "models": 1}}
        assert _setup_row(setup_id) is None

    def test_delete_draft_without_rows(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        with _foreign_keys_on():
            response = _call(client, "DELETE", f"/analysis-setups/{setup_id}")

        assert response.status_code == 200
        assert response.get_json() == {"deleted": {"collections": 0, "models": 0}}
        assert _setup_row(setup_id) is None

    def test_delete_other_users_setup_keeps_everything(
        self, client, db_session, tmp_path
    ):
        extraction_id = _make_extraction(user_id=OTHER_USER)
        outcome_id = _make_outcome(user_id=OTHER_USER)
        setup_id = _make_locked_setup(extraction_id, outcome_id, user_id=OTHER_USER)
        collection_id = _make_collection(extraction_id, setup_id)
        model_file = tmp_path / "theirs.joblib"
        model_file.write_bytes(b"model")
        model_id = _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=setup_id,
            collection_id=collection_id,
            user_id=OTHER_USER,
            model_path=str(model_file),
        )

        with _foreign_keys_on():
            response = _call(client, "DELETE", f"/analysis-setups/{setup_id}")

        _assert_not_found(response)
        assert _setup_row(setup_id) is not None
        assert _row("FeatureCollection", collection_id) is not None
        assert _row("Model", model_id) is not None
        assert model_file.exists()

    def test_delete_unknown_setup_is_404(self, client, db_session):
        response = _call(client, "DELETE", "/analysis-setups/9999")
        _assert_not_found(response)
        assert response.get_json()["error"]


# ===========================================================================
# Labels lock
# ===========================================================================


class TestLabelsLock:
    def _labels(self, outcome_id):
        from quantimage2_backend_common.models import Label

        return {
            label.patient_id: label.label_content
            for label in Label.query.filter_by(label_category_id=outcome_id).all()
        }

    def test_saving_labels_on_locked_outcome_is_409_and_keeps_labels(
        self, client, db_session
    ):
        outcome_id = _make_outcome(
            labels=_classification_labels({"P1": "1", "P2": "0"}), locked=True
        )

        response = _call(
            client,
            "POST",
            f"/labels/{outcome_id}",
            {"label_map": {"P1": {"Outcome": "0"}, "P2": {"Outcome": "1"}}},
        )

        assert response.status_code == 409
        assert self._labels(outcome_id) == {
            "P1": {"Outcome": "1"},
            "P2": {"Outcome": "0"},
        }

    def test_saving_labels_on_unlocked_own_outcome_still_works(
        self, client, db_session
    ):
        outcome_id = _make_outcome(labels=_classification_labels({"P1": "1"}))

        response = _call(
            client,
            "POST",
            f"/labels/{outcome_id}",
            {"label_map": {"P1": {"Outcome": "0"}, "P2": {"Outcome": "1"}}},
        )

        assert response.status_code == 200
        assert self._labels(outcome_id) == {
            "P1": {"Outcome": "0"},
            "P2": {"Outcome": "1"},
        }

    def test_deleting_locked_outcome_is_409(self, client, db_session):
        outcome_id = _make_outcome(locked=True)

        response = _call(client, "DELETE", f"/labels/{outcome_id}")

        assert response.status_code == 409
        assert _row("LabelCategory", outcome_id) is not None
        assert len(self._labels(outcome_id)) == len(PATIENTS)

    def test_deleting_outcome_used_by_draft_setup_is_409(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        _make_setup(extraction_id, outcome_id)  # draft, outcome not locked

        response = _call(client, "DELETE", f"/labels/{outcome_id}")

        assert response.status_code == 409
        assert _row("LabelCategory", outcome_id) is not None
        assert len(self._labels(outcome_id)) == len(PATIENTS)

    def test_deleting_unused_unlocked_outcome_still_works(self, client, db_session):
        outcome_id = _make_outcome()

        response = _call(client, "DELETE", f"/labels/{outcome_id}")

        assert response.status_code == 200
        assert _row("LabelCategory", outcome_id) is None
        assert self._labels(outcome_id) == {}

    def test_renaming_locked_outcome_is_allowed(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(name="Old", locked=True)
        setup_id = _make_locked_setup(extraction_id, outcome_id)

        response = _call(client, "PATCH", f"/labels/{outcome_id}", {"name": "New"})

        assert response.status_code == 200
        assert _row("LabelCategory", outcome_id).name == "New"
        assert _row("LabelCategory", outcome_id).locked_at is not None
        setup = _call(client, "GET", f"/analysis-setups/{setup_id}").get_json()
        assert setup["label_category"] == "New"

    @pytest.mark.parametrize(
        "method, body",
        [
            ("POST", {"label_map": {"P1": {"Outcome": "0"}}}),
            ("PATCH", {"name": "Hijacked"}),
            ("DELETE", None),
        ],
    )
    def test_other_users_outcome_is_404_and_untouched(
        self, client, db_session, method, body
    ):
        outcome_id = _make_outcome(
            user_id=OTHER_USER,
            name="Theirs",
            labels=_classification_labels({"P1": "1"}),
        )

        response = _call(client, method, f"/labels/{outcome_id}", body)

        assert response.status_code == 404
        category = _row("LabelCategory", outcome_id)
        assert category is not None
        assert category.name == "Theirs"
        assert self._labels(outcome_id) == {"P1": {"Outcome": "1"}}


# ===========================================================================
# Collections
# ===========================================================================


def _new_collection_body(extraction_id, setup_id, name="Sel", feature_ids=None):
    body = {
        "featureExtractionID": extraction_id,
        "name": name,
        "featureIDs": feature_ids if feature_ids is not None else [RAD_MEAN],
        # Ignored by the server: the split comes from the setup
        "dataSplittingType": "fulldataset",
        "trainTestSplitType": "manual",
        "trainingPatients": ["X1", "X2"],
        "testPatients": ["X3"],
    }
    if setup_id is not None:
        body["setupID"] = setup_id
    return body


class TestCreateCollection:
    def test_collection_takes_split_from_locked_setup_and_ignores_body(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(
            extraction_id,
            outcome_id,
            train_test_split_type="automatic",
            training=["P1", "P2", "P3"],
            test=["P4", "P5"],
        )

        response = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, setup_id),
        )

        assert response.status_code in (200, 201)
        collection = response.get_json()["collection"]
        assert collection["setup_id"] == setup_id
        assert collection["feature_extraction_id"] == extraction_id
        assert collection["feature_ids"] == [RAD_MEAN]
        assert collection["data_splitting_type"] == "traintest"
        assert collection["train_test_split_type"] == "automatic"
        assert collection["training_patients"] == ["P1", "P2", "P3"]
        assert collection["test_patients"] == ["P4", "P5"]
        row = _row("FeatureCollection", collection["id"])
        assert row.setup_id == setup_id
        assert row.training_patients == ["P1", "P2", "P3"]
        assert row.data_splitting_type == "traintest"

    def test_missing_setup_id_is_400(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()

        response = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, None),
        )

        assert response.status_code == 400
        assert FeatureCollection.query.count() == 0

    def test_unknown_setup_is_404(self, client, db_session):
        extraction_id = _make_extraction()

        response = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, 9999),
        )

        assert response.status_code == 404

    def test_other_users_setup_is_404(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction(user_id=OTHER_USER)
        outcome_id = _make_outcome(user_id=OTHER_USER)
        setup_id = _make_locked_setup(extraction_id, outcome_id, user_id=OTHER_USER)

        response = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, setup_id),
        )

        assert response.status_code == 404
        assert FeatureCollection.query.count() == 0

    def test_setup_on_another_extraction_is_400(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        other_extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(other_extraction_id, outcome_id)

        response = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, setup_id),
        )

        assert response.status_code == 400
        assert FeatureCollection.query.count() == 0

    @pytest.mark.parametrize("kind", ["draft", "unassigned"])
    def test_draft_or_unassigned_setup_is_409(self, client, db_session, kind):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        if kind == "draft":
            setup_id = _make_setup(
                extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
            )
        else:
            setup_id = _make_setup(extraction_id, None, kind="unassigned")

        response = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, setup_id),
        )

        assert response.status_code == 409
        assert FeatureCollection.query.count() == 0

    def test_same_name_and_features_in_two_setups_gives_two_collections(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        s1 = _make_locked_setup(extraction_id, outcome_id)
        s2 = _make_locked_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )

        r1 = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, s1),
        )
        r2 = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, s2),
        )

        c1 = r1.get_json()["collection"]
        c2 = r2.get_json()["collection"]
        assert c1["id"] != c2["id"]
        assert c1["setup_id"] == s1
        assert c2["setup_id"] == s2

    def test_same_name_and_features_in_same_setup_is_deduplicated(
        self, client, db_session
    ):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        s1 = _make_locked_setup(extraction_id, outcome_id)

        r1 = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, s1),
        )
        r2 = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, s1),
        )

        assert r1.get_json()["collection"]["id"] == r2.get_json()["collection"]["id"]
        assert FeatureCollection.query.count() == 1


class TestCollectionListAndPatch:
    def test_list_includes_setup_id_and_filters_by_setup(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        s1 = _make_locked_setup(extraction_id, outcome_id)
        s2 = _make_locked_setup(extraction_id, outcome_id)
        a = _make_collection(extraction_id, s1, name="A")
        b = _make_collection(extraction_id, s1, name="B")
        c = _make_collection(extraction_id, s2, name="C")

        all_response = _call(
            client, "GET", f"/feature-collections/extraction/{extraction_id}"
        )
        filtered = _call(
            client,
            "GET",
            f"/feature-collections/extraction/{extraction_id}?setup_id={s1}",
        )

        assert all_response.status_code == 200
        all_items = [item["collection"] for item in all_response.get_json()]
        assert sorted(item["id"] for item in all_items) == sorted([a, b, c])
        assert {item["id"]: item["setup_id"] for item in all_items} == {
            a: s1,
            b: s1,
            c: s2,
        }
        assert filtered.status_code == 200
        assert sorted(item["collection"]["id"] for item in filtered.get_json()) == (
            sorted([a, b])
        )

    def test_patch_accepts_name_and_feature_ids(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        collection_id = _make_collection(extraction_id, setup_id, name="Old")

        response = _call(
            client,
            "PATCH",
            f"/feature-collections/{collection_id}",
            {"name": "New", "feature_ids": [RAD_MEAN, RAD_ENERGY]},
        )

        assert response.status_code == 200
        row = _row("FeatureCollection", collection_id)
        assert row.name == "New"
        assert row.feature_ids == [RAD_MEAN, RAD_ENERGY]
        assert row.setup_id == setup_id

    @pytest.mark.parametrize(
        "body",
        [
            {"setup_id": "OTHER"},
            {"training_patients": ["X1"]},
            {"data_splitting_type": "fulldataset"},
            {"feature_extraction_id": 9999},
            {"name": "Ok", "test_patients": ["X9"]},
        ],
        ids=["setup", "training", "splitting", "extraction", "name-plus-test"],
    )
    def test_patch_other_keys_is_400_and_unchanged(self, client, db_session, body):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        other_setup = _make_locked_setup(extraction_id, outcome_id)
        collection_id = _make_collection(
            extraction_id,
            setup_id,
            name="Keep",
            data_splitting_type="traintest",
            train_test_split_type="automatic",
            training_patients=["P1"],
            test_patients=["P2"],
        )
        if body.get("setup_id") == "OTHER":
            body = {"setup_id": other_setup}

        response = _call(client, "PATCH", f"/feature-collections/{collection_id}", body)

        assert response.status_code == 400
        row = _row("FeatureCollection", collection_id)
        assert row.name == "Keep"
        assert row.setup_id == setup_id
        assert row.feature_extraction_id == extraction_id
        assert row.training_patients == ["P1"]
        assert row.test_patients == ["P2"]
        assert row.data_splitting_type == "traintest"

    def test_patch_other_users_collection_is_404(self, client, db_session):
        extraction_id = _make_extraction(user_id=OTHER_USER)
        collection_id = _make_collection(extraction_id, None, name="Theirs")

        response = _call(
            client, "PATCH", f"/feature-collections/{collection_id}", {"name": "Mine"}
        )

        assert response.status_code == 404
        assert _row("FeatureCollection", collection_id).name == "Theirs"


class TestCopyCollection:
    def _copy(self, client, collection_id, setup_id, user=USER):
        return _call(
            client,
            "POST",
            f"/feature-collections/{collection_id}/copy",
            {"setup_id": setup_id},
            user=user,
        )

    def test_copy_into_locked_setup_of_same_extraction(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection, Model

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source_setup = _make_locked_setup(extraction_id, outcome_id)
        target_setup = _make_locked_setup(
            extraction_id, outcome_id, training=["P1", "P2", "P3"], test=["P4"]
        )
        collection_id = _make_collection(
            extraction_id,
            source_setup,
            name="Radiomics",
            feature_ids=[RAD_MEAN, CLIN_FILE],
        )
        _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=source_setup,
            collection_id=collection_id,
        )

        response = self._copy(client, collection_id, target_setup)

        assert response.status_code == 201
        data = response.get_json()
        assert {"collection", "modalities", "rois", "features"} <= set(data)
        copy = data["collection"]
        assert copy["id"] != collection_id
        assert copy["name"] == "Radiomics (copy)"
        assert copy["setup_id"] == target_setup
        assert copy["feature_extraction_id"] == extraction_id
        assert copy["feature_ids"] == [RAD_MEAN, CLIN_FILE]
        assert copy["training_patients"] == ["P1", "P2", "P3"]
        assert copy["test_patients"] == ["P4"]
        # Models are not copied
        assert Model.query.filter_by(feature_collection_id=copy["id"]).count() == 0
        assert Model.query.filter_by(setup_id=target_setup).count() == 0
        # Source untouched
        assert _row("FeatureCollection", collection_id).setup_id == source_setup
        assert FeatureCollection.query.count() == 2

    def test_copy_out_of_unassigned_setup_into_locked_setup(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        unassigned = _make_setup(extraction_id, None, kind="unassigned")
        target_setup = _make_locked_setup(extraction_id, outcome_id)
        collection_id = _make_collection(extraction_id, unassigned, name="Orphan")

        response = self._copy(client, collection_id, target_setup)

        assert response.status_code == 201
        assert response.get_json()["collection"]["setup_id"] == target_setup
        assert response.get_json()["collection"]["name"] == "Orphan (copy)"

    def test_copy_into_setup_of_another_extraction_is_400(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        other_extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source_setup = _make_locked_setup(extraction_id, outcome_id)
        target_setup = _make_locked_setup(other_extraction_id, outcome_id)
        collection_id = _make_collection(extraction_id, source_setup)

        response = self._copy(client, collection_id, target_setup)

        assert response.status_code == 400
        assert FeatureCollection.query.count() == 1

    @pytest.mark.parametrize("kind", ["draft", "unassigned"])
    def test_copy_into_draft_or_unassigned_setup_is_409(self, client, db_session, kind):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source_setup = _make_locked_setup(extraction_id, outcome_id)
        if kind == "draft":
            target_setup = _make_setup(extraction_id, outcome_id)
        else:
            target_setup = _make_setup(extraction_id, None, kind="unassigned")
        collection_id = _make_collection(extraction_id, source_setup)

        response = self._copy(client, collection_id, target_setup)

        assert response.status_code == 409
        assert FeatureCollection.query.count() == 1

    def test_copy_other_users_collection_is_404(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        foreign_outcome = _make_outcome(user_id=OTHER_USER)
        foreign_setup = _make_locked_setup(
            foreign_extraction, foreign_outcome, user_id=OTHER_USER
        )
        collection_id = _make_collection(foreign_extraction, foreign_setup)
        # Target is the caller's own locked setup
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        target_setup = _make_locked_setup(extraction_id, outcome_id)

        response = self._copy(client, collection_id, target_setup)

        _assert_not_found(response)
        assert FeatureCollection.query.count() == 1

    def test_copy_into_other_users_setup_is_404(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source_setup = _make_locked_setup(extraction_id, outcome_id)
        collection_id = _make_collection(extraction_id, source_setup)
        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        foreign_setup = _make_locked_setup(
            foreign_extraction, _make_outcome(user_id=OTHER_USER), user_id=OTHER_USER
        )

        response = self._copy(client, collection_id, foreign_setup)

        _assert_not_found(response)
        assert FeatureCollection.query.count() == 1


# ===========================================================================
# Training
# ===========================================================================


def _train_body(extraction_id, setup_id, collection_id=None, **extra):
    body = {
        "extraction-id": extraction_id,
        "collection-id": collection_id,
        "studies": [{"study": "s1"}],
        "album": {"album_id": ALBUM, "name": "Album"},
        # Everything below must be ignored by the server
        "label-category-id": 424242,
        "labels": [["X1", "1"], ["X2", "0"]],
        "data-splitting-type": "fulldataset",
        "train-test-split-type": "manual",
        "training-patients": ["X1", "X2"],
        "test-patients": ["X3"],
    }
    if setup_id is not None:
        body["setup-id"] = setup_id
    body.update(extra)
    return body


def _train(client, album_id, body, user=USER):
    with patch("routes.models.train_model", return_value=3) as train_mock:
        response = _call(client, "POST", f"/models/{album_id}", body, user=user)
    return response, train_mock


class TestTraining:
    def test_training_uses_setup_outcome_split_and_db_labels(self, client, db_session):
        extraction_id = _make_extraction()
        decoy_outcome = _make_outcome(name="Decoy")
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": "0"},
                "P3": {"Outcome": "1"},
                "P4": {"Outcome": "0"},
                "P5": {"Outcome": "1"},
                "P6": {"Outcome": "0"},
            }
        )
        setup_id = _make_locked_setup(
            extraction_id,
            outcome_id,
            train_test_split_type="automatic",
            training=["P1", "P2", "P3", "P4"],
            test=["P5", "P6"],
        )
        collection_id = _make_collection(extraction_id, setup_id)

        body = _train_body(
            extraction_id,
            setup_id,
            collection_id,
            **{"label-category-id": decoy_outcome},
        )
        response, train_mock = _train(client, ALBUM, body)

        assert response.status_code == 200
        assert response.get_json() == {
            "training-id": f"train_{extraction_id}_s{setup_id}_{collection_id}",
            "n-steps": 3,
        }
        train_mock.assert_called_once()
        kwargs = train_mock.call_args.kwargs
        assert kwargs["extraction_id"] == extraction_id
        assert kwargs["collection_id"] == collection_id
        assert kwargs["setup_id"] == setup_id
        assert kwargs["user_id"] == USER
        assert kwargs["album"] == body["album"]
        assert kwargs["studies"] == body["studies"]
        assert kwargs["feature_selection"] is None
        assert kwargs["label_category"].id == outcome_id
        assert kwargs["data_splitting_type"] == "traintest"
        assert kwargs["train_test_splitting_type"] == "automatic"
        assert kwargs["training_patients"] == ["P1", "P2", "P3", "P4"]
        assert kwargs["test_patients"] == ["P5", "P6"]
        gt = {row[0]: list(row[1:]) for row in kwargs["gt"]}
        for pid, value in {
            "P1": "1",
            "P2": "0",
            "P3": "1",
            "P4": "0",
            "P5": "1",
            "P6": "0",
        }.items():
            assert gt[pid] == [value]
        assert "X1" not in gt and "X2" not in gt

    def test_survival_ground_truth_rows_are_time_then_event(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            label_type="Survival",
            labels={
                "P1": {"Time": "10", "Event": "1"},
                "P2": {"Time": "20", "Event": "0"},
                "P3": {"Time": "30", "Event": "1"},
            },
        )
        setup_id = _make_locked_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id)
        )

        assert response.status_code == 200
        kwargs = train_mock.call_args.kwargs
        assert kwargs["label_category"].label_type == "Survival"
        gt = {row[0]: list(row[1:]) for row in kwargs["gt"]}
        assert gt["P1"] == ["10", "1"]
        assert gt["P2"] == ["20", "0"]
        assert gt["P3"] == ["30", "1"]

    def test_fulldataset_setup_passes_null_test_patients(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(
            extraction_id,
            outcome_id,
            data_splitting_type="fulldataset",
            training=["P1", "P2", "P3", "P4"],
            test=None,
        )

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id)
        )

        assert response.status_code == 200
        kwargs = train_mock.call_args.kwargs
        assert kwargs["data_splitting_type"] == "fulldataset"
        assert kwargs["training_patients"] == ["P1", "P2", "P3", "P4"]
        assert kwargs["test_patients"] is None
        assert {row[0] for row in kwargs["gt"]} >= {"P1", "P2", "P3", "P4"}

    def test_all_features_training_id_has_setup_and_no_collection(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id, None)
        )

        assert response.status_code == 200
        assert response.get_json()["training-id"] == (
            f"train_{extraction_id}_s{setup_id}"
        )
        assert train_mock.call_args.kwargs["collection_id"] is None

    def test_missing_setup_id_is_400(self, client, db_session):
        extraction_id = _make_extraction()

        response, train_mock = _train(client, ALBUM, _train_body(extraction_id, None))

        assert response.status_code == 400
        train_mock.assert_not_called()

    def test_unknown_setup_is_404(self, client, db_session):
        extraction_id = _make_extraction()

        response, train_mock = _train(client, ALBUM, _train_body(extraction_id, 9999))

        assert response.status_code == 404
        train_mock.assert_not_called()

    def test_other_users_setup_is_404(self, client, db_session):
        extraction_id = _make_extraction(user_id=OTHER_USER)
        outcome_id = _make_outcome(user_id=OTHER_USER)
        setup_id = _make_locked_setup(extraction_id, outcome_id, user_id=OTHER_USER)

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id)
        )

        assert response.status_code == 404
        train_mock.assert_not_called()

    def test_other_users_extraction_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)

        response, train_mock = _train(
            client, ALBUM, _train_body(foreign_extraction, setup_id)
        )

        assert response.status_code == 404
        train_mock.assert_not_called()

    def test_setup_of_another_extraction_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        other_extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(other_extraction_id, outcome_id)

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id)
        )

        assert response.status_code == 400
        train_mock.assert_not_called()

    def test_collection_from_another_setup_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        other_setup = _make_locked_setup(extraction_id, outcome_id)
        foreign_collection = _make_collection(extraction_id, other_setup)

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id, foreign_collection)
        )

        assert response.status_code == 400
        train_mock.assert_not_called()

    def test_other_users_collection_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        foreign_collection = _make_collection(foreign_extraction, None)

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id, foreign_collection)
        )

        assert response.status_code == 404
        train_mock.assert_not_called()

    @pytest.mark.parametrize("kind", ["draft", "unassigned"])
    def test_draft_or_unassigned_setup_is_409(self, client, db_session, kind):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        if kind == "draft":
            setup_id = _make_setup(
                extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
            )
        else:
            setup_id = _make_setup(extraction_id, None, kind="unassigned")

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id)
        )

        assert response.status_code == 409
        train_mock.assert_not_called()


class TestTrainingServiceForwardsSetup:
    """service.machine_learning.train_model must hand setup_id to the worker."""

    def test_send_task_receives_setup_id_and_setup_training_id(self, app, db_session):
        from flask import g
        from service.machine_learning import train_model

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        category = _row("LabelCategory", outcome_id)
        patients = [f"P{i}" for i in range(1, 11)]
        training, test = patients[:7], patients[7:]
        features_df = pd.DataFrame(
            {"PatientID": patients, "f1": [float(i) for i in range(10)]},
            index=pd.Index(patients, name="PatientID"),
        )
        labels_df = pd.DataFrame(
            {"Outcome": ["0", "1"] * 5}, index=pd.Index(patients, name="PatientID")
        )
        gt = [[p, v] for p, v in zip(patients, ["0", "1"] * 5)]

        celery = MagicMock()
        original = app.my_celery
        app.my_celery = celery
        try:
            with app.test_request_context():
                g.user = USER
                g.token = "fake-jwt-token"
                with patch(
                    "service.machine_learning.get_features_labels",
                    return_value=(features_df, labels_df),
                ), patch(
                    "service.machine_learning.get_clinical_features",
                    return_value=pd.DataFrame(),
                ):
                    train_model(
                        extraction_id=extraction_id,
                        collection_id=None,
                        album={"album_id": ALBUM, "name": "Album"},
                        studies=[],
                        feature_selection=None,
                        label_category=category,
                        data_splitting_type="traintest",
                        train_test_splitting_type="automatic",
                        training_patients=training,
                        test_patients=test,
                        gt=gt,
                        user_id=USER,
                        setup_id=55,
                    )
        finally:
            app.my_celery = original

        celery.send_task.assert_called_once()
        task_kwargs = celery.send_task.call_args.kwargs["kwargs"]
        assert task_kwargs["setup_id"] == 55
        assert task_kwargs["training_id"] == f"train_{extraction_id}_s55"


class TestModelsListing:
    def test_list_models_filters_by_setup_and_exposes_setup_fields(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        s1 = _make_locked_setup(extraction_id, outcome_id)
        s2 = _make_locked_setup(extraction_id, outcome_id)
        m1 = _make_model(
            extraction_id=extraction_id, label_category_id=outcome_id, setup_id=s1
        )
        m2 = _make_model(
            extraction_id=extraction_id, label_category_id=outcome_id, setup_id=s2
        )

        everything = _call(client, "GET", f"/models/{ALBUM}")
        filtered = _call(client, "GET", f"/models/{ALBUM}?setup_id={s1}")

        assert everything.status_code == 200
        by_id = {m["id"]: m for m in everything.get_json()}
        assert set(by_id) == {m1, m2}
        assert by_id[m1]["setup_id"] == s1
        assert by_id[m2]["setup_id"] == s2
        assert by_id[m1]["label_category_id"] == outcome_id
        assert filtered.status_code == 200
        assert [m["id"] for m in filtered.get_json()] == [m1]

    def test_list_models_with_null_label_category_does_not_crash(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        model_id = _make_model(extraction_id=extraction_id, label_category_id=None)

        response = _call(client, "GET", f"/models/{ALBUM}")

        assert response.status_code == 200
        [model] = response.get_json()
        assert model["id"] == model_id
        assert model["label_category_id"] is None
        assert model["label_category"] is None


# ===========================================================================
# Comparison, ROC and prediction plots
# ===========================================================================


def _classification_model(extraction_id, outcome_id, setup_id, user_id=USER, **kw):
    kw.setdefault(
        "test_scores_values", [{"auc": v} for v in (0.6, 0.7, 0.65, 0.72, 0.68)]
    )
    kw.setdefault(
        "test_predictions",
        {pid: {"prediction": i % 2} for i, pid in enumerate(["P7", "P8", "P9", "P10"])},
    )
    kw.setdefault(
        "test_predictions_probabilities",
        {
            pid: {"probabilities": [0.4, 0.6] if i % 2 else [0.7, 0.3]}
            for i, pid in enumerate(["P7", "P8", "P9", "P10"])
        },
    )
    kw.setdefault("test_metrics", {"auc": {"mean": 0.7}})
    kw.setdefault("train_predictions", kw["test_predictions"])
    kw.setdefault(
        "train_predictions_probabilities", kw["test_predictions_probabilities"]
    )
    return _make_model(
        extraction_id=extraction_id,
        label_category_id=outcome_id,
        setup_id=setup_id,
        user_id=user_id,
        **kw,
    )


COMPARE_ENDPOINTS = [
    ("POST", "/models/compare"),
    ("POST", "/models/compare-data"),
    ("POST", "/models/{first}/roc-curve-test-data"),
    ("POST", "/models/{first}/roc-curve-train-data"),
    ("POST", "/models/{first}/plot-test-predictions"),
    ("POST", "/models/{first}/plot-train-predictions"),
]
COMPARE_IDS = [
    "compare",
    "compare-data",
    "roc-test",
    "roc-train",
    "plot-test",
    "plot-train",
]


class TestCompareScope:
    def _setups(self):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        s1 = _make_locked_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3", "P4", "P5", "P6"],
            test=["P7", "P8", "P9", "P10"],
        )
        s2 = _make_locked_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3", "P4", "P5", "P6"],
            test=["P7", "P8", "P9", "P10"],
        )
        return extraction_id, outcome_id, s1, s2

    @pytest.mark.parametrize("method, url", COMPARE_ENDPOINTS, ids=COMPARE_IDS)
    def test_models_from_two_setups_are_400(self, client, db_session, method, url):
        extraction_id, outcome_id, s1, s2 = self._setups()
        a = _classification_model(extraction_id, outcome_id, s1)
        b = _classification_model(extraction_id, outcome_id, s2)

        response = _call(client, method, url.format(first=a), {"model_ids": [a, b]})

        assert response.status_code == 400
        assert response.get_json() == {"error": DIFFERENT_SETUPS_ERROR}

    @pytest.mark.parametrize("method, url", COMPARE_ENDPOINTS, ids=COMPARE_IDS)
    def test_other_users_model_is_404(self, client, db_session, method, url):
        extraction_id, outcome_id, s1, _ = self._setups()
        mine = _classification_model(extraction_id, outcome_id, s1)
        theirs = _classification_model(
            extraction_id, outcome_id, s1, user_id=OTHER_USER
        )

        response = _call(
            client, method, url.format(first=mine), {"model_ids": [mine, theirs]}
        )

        assert response.status_code == 404

    @pytest.mark.parametrize("method, url", COMPARE_ENDPOINTS, ids=COMPARE_IDS)
    def test_unknown_model_is_404(self, client, db_session, method, url):
        extraction_id, outcome_id, s1, _ = self._setups()
        mine = _classification_model(extraction_id, outcome_id, s1)

        response = _call(
            client, method, url.format(first=mine), {"model_ids": [mine, 9999]}
        )

        assert response.status_code == 404

    @pytest.mark.parametrize(
        "url",
        [
            "/models/{id}/roc-curve-test-data",
            "/models/{id}/roc-curve-train-data",
            "/models/{id}/plot-test-predictions",
            "/models/{id}/plot-train-predictions",
        ],
    )
    def test_single_other_users_model_via_get_is_404(self, client, db_session, url):
        extraction_id, outcome_id, s1, _ = self._setups()
        theirs = _classification_model(
            extraction_id, outcome_id, s1, user_id=OTHER_USER
        )

        response = _call(client, "GET", url.format(id=theirs))

        assert response.status_code == 404

    def test_compare_data_within_one_setup_works_and_has_no_warnings(
        self, client, db_session
    ):
        extraction_id, outcome_id, s1, _ = self._setups()
        a = _classification_model(
            extraction_id,
            outcome_id,
            s1,
            training=["P6", "P5", "P4", "P3", "P2", "P1"],  # same split, reordered
            test=["P10", "P9", "P8", "P7"],
        )
        b = _classification_model(
            extraction_id,
            outcome_id,
            s1,
            training=["P1", "P2", "P3", "P4", "P5", "P6"],
            test=["P7", "P8", "P9", "P10"],
        )

        response = _call(client, "POST", "/models/compare-data", {"model_ids": [a, b]})

        assert response.status_code == 200
        data = response.get_json()
        assert data["model_ids"] == [a, b]
        assert set(data["p_values"]) == {f"model_{a}", f"model_{b}"}
        assert data["warnings"] == {"different_split_model_ids": []}

    def test_compare_data_flags_models_whose_split_differs_from_legacy_setup(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(locked=True)
        legacy = _make_setup(
            extraction_id,
            outcome_id,
            kind="legacy",
            locked=True,
            mixed_splits=True,
            training=["P1", "P2", "P3", "P4", "P5", "P6"],
            test=["P7", "P8", "P9", "P10"],
        )
        same = _classification_model(
            extraction_id,
            outcome_id,
            legacy,
            training=["P3", "P2", "P1", "P6", "P5", "P4"],
            test=["P10", "P9", "P8", "P7"],
        )
        moved = _classification_model(
            extraction_id,
            outcome_id,
            legacy,
            training=["P1", "P2", "P3", "P4", "P5", "P7"],
            test=["P6", "P8", "P9", "P10"],
        )
        full = _classification_model(
            extraction_id,
            outcome_id,
            legacy,
            data_splitting_type="fulldataset",
            training=PATIENTS,
            test=None,
        )

        response = _call(
            client,
            "POST",
            "/models/compare-data",
            {"model_ids": [same, moved, full]},
        )

        assert response.status_code == 200
        flagged = response.get_json()["warnings"]["different_split_model_ids"]
        assert sorted(flagged) == sorted([moved, full])

    def test_compare_csv_within_one_setup_still_works(self, client, db_session):
        extraction_id, outcome_id, s1, _ = self._setups()
        a = _classification_model(extraction_id, outcome_id, s1)
        b = _classification_model(extraction_id, outcome_id, s1)

        response = _call(client, "POST", "/models/compare", {"model_ids": [a, b]})

        assert response.status_code == 200
        assert response.mimetype == "text/csv"
        assert f"model_{a}" in response.get_data(as_text=True)

    def test_plot_predictions_within_one_setup_still_works(self, client, db_session):
        extraction_id, outcome_id, s1, _ = self._setups()
        a = _classification_model(extraction_id, outcome_id, s1)
        b = _classification_model(extraction_id, outcome_id, s1)

        response = _call(
            client,
            "POST",
            f"/models/{a}/plot-test-predictions",
            {"model_ids": [a, b]},
        )

        assert response.status_code == 200
        assert [m["model_id"] for m in response.get_json()] == [a, b]


# ===========================================================================
# Other consumers: FDR, feature-details, extraction summary
# ===========================================================================


def _bind_compute_fdr(call):
    from service.FDR import compute_fdr as real

    return inspect.signature(real).bind(*call.args, **call.kwargs).arguments


def _fdr_body(extraction_id, outcome_id, setup_id=None, training=("X1", "X2")):
    body = {
        "extraction_id": extraction_id,
        "collection_id": None,
        "album": {"album_id": ALBUM},
        "album_studies": [],
        "label_category_id": outcome_id,
        "labels": [],
        "training_patients": list(training),
        "selected_feature_ids": [RAD_MEAN],
        "fdr_threshold_list": [1.0],
    }
    if setup_id is not None:
        body["setup_id"] = setup_id
    return body


class TestFDRWithSetup:
    def _post(self, client, body):
        with patch("routes.FDR.compute_fdr", return_value=[]) as compute:
            response = _call(client, "POST", "/fdr/simpleFDR", body)
        return response, compute

    def test_setup_patients_replace_body_patients(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(
            extraction_id, outcome_id, training=["P1", "P2", "P3"], test=["P4"]
        )

        response, compute = self._post(
            client, _fdr_body(extraction_id, outcome_id, setup_id)
        )

        assert response.status_code == 200
        args = _bind_compute_fdr(compute.call_args)
        assert args["label_category"].id == outcome_id
        assert list(args["training_patients"]) == ["P1", "P2", "P3"]

    def test_setup_outcome_replaces_body_outcome(self, client, db_session):
        extraction_id = _make_extraction()
        body_outcome = _make_outcome(name="Body")
        setup_outcome = _make_outcome(name="Setup")
        setup_id = _make_locked_setup(
            extraction_id, setup_outcome, training=["P1", "P2"], test=["P3"]
        )

        response, compute = self._post(
            client, _fdr_body(extraction_id, body_outcome, setup_id)
        )

        assert response.status_code == 200
        args = _bind_compute_fdr(compute.call_args)
        assert args["label_category"].id == setup_outcome

    def test_other_users_setup_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        foreign_setup = _make_locked_setup(
            foreign_extraction, _make_outcome(user_id=OTHER_USER), user_id=OTHER_USER
        )

        response, compute = self._post(
            client, _fdr_body(extraction_id, outcome_id, foreign_setup)
        )

        assert response.status_code == 404
        compute.assert_not_called()

    def test_without_setup_uses_body_outcome_and_patients_as_before(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()

        response, compute = self._post(
            client, _fdr_body(extraction_id, outcome_id, training=("P1", "P2"))
        )

        assert response.status_code == 200
        args = _bind_compute_fdr(compute.call_args)
        assert args["label_category"].id == outcome_id
        assert list(args["training_patients"]) == ["P1", "P2"]


class TestFeatureDetailsWithSetup:
    def _get(self, client, url):
        features_df = pd.DataFrame(
            {
                "PatientID": ["P1", "P2"],
                "Modality": ["CT", "CT"],
                "ROI": ["GTV", "GTV"],
                "original_firstorder_Mean": [1.0, 2.0],
            }
        )
        chart_df = pd.DataFrame({"P1": [1.0]}, index=[RAD_MEAN])
        with patch(
            "routes.features.get_features_cache_or_db",
            return_value=(features_df.columns, features_df),
        ), patch(
            "routes.features.format_chart_data", return_value=chart_df
        ) as chart, patch(
            "eventlet.tpool.execute", side_effect=lambda f, *a, **k: f(*a, **k)
        ):
            response = _call(client, "GET", url)
        return response, chart

    def test_setup_outcome_is_used_for_ranking(self, client, db_session):
        from quantimage2_backend_common.models import AlbumOutcome

        extraction_id = _make_extraction()
        current_outcome = _make_outcome(name="Current")
        setup_outcome = _make_outcome(name="InSetup")
        AlbumOutcome(ALBUM, USER, current_outcome).save_to_db()
        setup_id = _make_locked_setup(
            extraction_id, setup_outcome, training=["P1", "P2"], test=["P3"]
        )

        response, chart = self._get(
            client, f"/extractions/{extraction_id}/feature-details?setup_id={setup_id}"
        )

        assert response.status_code == 200
        _, label_category, labels = chart.call_args.args[:3]
        assert label_category.id == setup_outcome
        assert all(label.label_category_id == setup_outcome for label in labels)

    def test_without_setup_uses_album_current_outcome_as_before(
        self, client, db_session
    ):
        from quantimage2_backend_common.models import AlbumOutcome

        extraction_id = _make_extraction()
        current_outcome = _make_outcome(name="Current")
        AlbumOutcome(ALBUM, USER, current_outcome).save_to_db()

        response, chart = self._get(
            client, f"/extractions/{extraction_id}/feature-details"
        )

        assert response.status_code == 200
        _, label_category, labels = chart.call_args.args[:3]
        assert label_category.id == current_outcome
        assert len(labels) == len(PATIENTS)

    def test_other_users_setup_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        foreign_setup = _make_locked_setup(
            foreign_extraction, _make_outcome(user_id=OTHER_USER), user_id=OTHER_USER
        )

        response, chart = self._get(
            client,
            f"/extractions/{extraction_id}/feature-details?setup_id={foreign_setup}",
        )

        assert response.status_code == 404
        chart.assert_not_called()


class TestExtractionSummaryWithSetup:
    def _extraction_with_its_own_split(self):
        return _make_extraction(
            data_splitting_type="traintest",
            train_test_split_type="manual",
            training_patients=["P1", "P2", "P3", "P4", "P5"],
            test_patients=["P6", "P7", "P8"],
        )

    def test_summary_dataset_uses_setup_split(self, client, db_session):
        extraction_id = self._extraction_with_its_own_split()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(
            extraction_id,
            outcome_id,
            data_splitting_type="fulldataset",
            train_test_split_type="automatic",
            training=["P1", "P2"],
            test=None,
        )

        response = _call(
            client, "GET", f"/extractions/{extraction_id}/summary?setup_id={setup_id}"
        )

        assert response.status_code == 200
        dataset = response.get_json()["dataset"]
        assert dataset["data_splitting_type"] == "fulldataset"
        assert dataset["train_test_split_type"] == "automatic"
        assert dataset["training_patients"] == 2
        assert dataset["test_patients"] is None

    def test_summary_without_setup_uses_extraction_split_as_before(
        self, client, db_session
    ):
        extraction_id = self._extraction_with_its_own_split()

        response = _call(client, "GET", f"/extractions/{extraction_id}/summary")

        assert response.status_code == 200
        dataset = response.get_json()["dataset"]
        assert dataset["data_splitting_type"] == "traintest"
        assert dataset["train_test_split_type"] == "manual"
        assert dataset["training_patients"] == 5
        assert dataset["test_patients"] == 3

    def test_summary_with_other_users_setup_is_404(self, client, db_session):
        extraction_id = self._extraction_with_its_own_split()
        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        foreign_setup = _make_locked_setup(
            foreign_extraction, _make_outcome(user_id=OTHER_USER), user_id=OTHER_USER
        )

        response = _call(
            client,
            "GET",
            f"/extractions/{extraction_id}/summary?setup_id={foreign_setup}",
        )

        assert response.status_code == 404
