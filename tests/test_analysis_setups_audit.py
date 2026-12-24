"""
Adversarial audit tests for analysis setups (issue #61).

Complements the frozen ``tests/test_analysis_setups.py`` with misuse,
security-relevant inputs, state transitions and gaps the frozen tests would not
catch. Expected behaviour follows the issue contract plus the user-approved
decisions (complete label, lock removes unlabelled patients, server-side
training labels, etc.). Where a test only asserts "no 5xx" it is because the
exact status is unspecified but a crash never is acceptable.
"""

from unittest.mock import patch

import pytest

from tests.test_analysis_setups import (
    ALBUM,
    CLIN_FILE,
    CLIN_LEGACY,
    DIFFERENT_SETUPS_ERROR,
    OTHER_ALBUM,
    OTHER_USER,
    PATIENTS,
    RAD_ENERGY,
    RAD_GLCM,
    RAD_MEAN,
    USER,
    _assert_not_found,
    _bind_compute_fdr,
    _call,
    _classification_model,
    _extraction_boundary,
    _fdr_body,
    _foreign_keys_on,
    _make_collection,
    _make_extraction,
    _make_locked_setup,
    _make_model,
    _make_outcome,
    _make_setup,
    _new_collection_body,
    _row,
    _setup_row,
    _train,
    _train_body,
)


def _not_5xx(response):
    assert response.status_code < 500, (response.status_code, response.data[:300])


def _setup_count():
    from quantimage2_backend_common.models import AnalysisSetup

    return AnalysisSetup.query.count()


# ===========================================================================
# Create / patch: garbage and cross-user inputs
# ===========================================================================


class TestCreateSetupMisuse:
    @pytest.mark.parametrize(
        "body",
        [None, [], "name", {"name": "   ", "label_category_id": "X"}, {"name": 5}],
        ids=["null", "list", "string", "blank-name", "int-name"],
    )
    def test_garbage_body_is_4xx_and_creates_nothing(self, client, db_session, body):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        if isinstance(body, dict) and body.get("label_category_id") == "X":
            body = {**body, "label_category_id": outcome_id}

        response = _call(
            client, "POST", f"/analysis-setups/extraction/{extraction_id}", body
        )

        assert 400 <= response.status_code < 500
        assert _setup_count() == 0

    def test_missing_label_category_is_4xx_and_creates_nothing(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "No outcome"},
        )
        assert 400 <= response.status_code < 500
        assert _setup_count() == 0

    def test_outcome_of_same_user_but_other_album_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        other_album_outcome = _make_outcome(album_id=OTHER_ALBUM)

        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "X", "label_category_id": other_album_outcome},
        )

        _assert_not_found(response)
        assert _setup_count() == 0

    def test_list_by_album_hides_other_users_setups_in_same_album(
        self, client, db_session
    ):
        mine = _make_setup(_make_extraction(), _make_outcome(), name="Mine")
        theirs_extraction = _make_extraction(user_id=OTHER_USER)
        _make_setup(
            theirs_extraction,
            _make_outcome(user_id=OTHER_USER),
            user_id=OTHER_USER,
            name="Theirs",
        )

        response = _call(client, "GET", f"/analysis-setups/album/{ALBUM}")

        assert response.status_code == 200
        assert [s["id"] for s in response.get_json()] == [mine]


class TestPatchSetupMisuse:
    @pytest.mark.parametrize(
        "body",
        [None, [], {}],
        ids=["null", "list", "empty"],
    )
    def test_null_or_empty_body_is_4xx_and_unchanged(self, client, db_session, body):
        extraction_id = _make_extraction()
        setup_id = _make_setup(extraction_id, _make_outcome(), name="Keep")

        response = _call(client, "PATCH", f"/analysis-setups/{setup_id}", body)

        _not_5xx(response)
        assert _setup_row(setup_id).name == "Keep"

    @pytest.mark.parametrize(
        "key, value",
        [
            ("training_patients", "P1"),
            ("training_patients", {"P1": 1}),
            ("test_patients", [1, 2]),
            ("test_patients", [["P1"]]),
            ("name", ""),
            ("name", None),
        ],
    )
    def test_invalid_values_are_400_and_unchanged(self, client, db_session, key, value):
        extraction_id = _make_extraction()
        setup_id = _make_setup(
            extraction_id, _make_outcome(), name="Keep", training=["P1"], test=["P2"]
        )

        response = _call(client, "PATCH", f"/analysis-setups/{setup_id}", {key: value})

        assert response.status_code == 400
        row = _setup_row(setup_id)
        assert row.name == "Keep"
        assert row.training_patients == ["P1"]
        assert row.test_patients == ["P2"]

    def test_patch_outcome_to_own_outcome_of_other_album_is_404(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        other_album_outcome = _make_outcome(album_id=OTHER_ALBUM)
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"label_category_id": other_album_outcome},
        )

        _assert_not_found(response)
        assert _setup_row(setup_id).label_category_id == outcome_id

    def test_patch_cross_user_outcome_on_locked_setup_never_applies(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        foreign = _make_outcome(user_id=OTHER_USER)
        setup_id = _make_locked_setup(extraction_id, outcome_id)

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"label_category_id": foreign},
        )

        assert response.status_code in (404, 409)
        assert _setup_row(setup_id).label_category_id == outcome_id

    def test_locked_setup_patch_mixing_name_and_split_is_409_and_atomic(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome(), name="Old")

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"name": "New", "test_patients": ["P9"]},
        )

        assert response.status_code == 409
        row = _setup_row(setup_id)
        assert row.name == "Old"
        assert row.test_patients == ["P7", "P8"]

    def test_locked_setup_patch_same_outcome_value_is_still_409(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"label_category_id": outcome_id},
        )

        assert response.status_code == 409

    def test_locked_legacy_setup_can_be_renamed_but_not_resplit(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(
            extraction_id, _make_outcome(), kind="legacy", mixed_splits=True
        )

        renamed = _call(
            client, "PATCH", f"/analysis-setups/{setup_id}", {"name": "Renamed"}
        )
        resplit = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"data_splitting_type": "fulldataset"},
        )

        assert renamed.status_code == 200
        assert resplit.status_code == 409
        row = _setup_row(setup_id)
        assert row.name == "Renamed"
        assert row.data_splitting_type == "traintest"

    def test_patch_does_not_lock_setup_or_outcome(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"training_patients": ["P1"], "test_patients": ["P2"]},
        )

        assert response.status_code == 200
        assert response.get_json()["locked_at"] is None
        assert _row("LabelCategory", outcome_id).locked_at is None


# ===========================================================================
# Lock
# ===========================================================================


class TestLockAudit:
    def _lock(self, client, setup_id, patients=None):
        with _extraction_boundary(patients):
            return _call(client, "POST", f"/analysis-setups/{setup_id}/lock")

    def test_incomplete_label_variants_are_all_removed(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": 0},  # int zero is a real value
                "P3": {"Outcome": "Undefined"},
                "P4": {"Outcome": ""},
                "P5": {"Outcome": None},
                "P6": {},
                "P7": {"Outcome": "0"},
                "P8": {"Outcome": "  "},
                "P9": {"Other": "1"},
            }
        )
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3", "P4", "P5", "P6"],
            test=["P7", "P8", "P9", "P10"],  # P10 has no label row at all
        )

        response = self._lock(client, setup_id)

        assert response.status_code == 200, response.get_json()
        data = response.get_json()
        assert data["training_patients"] == ["P1", "P2"]
        assert data["test_patients"] == ["P7"]
        assert data["removed_unlabelled_patients"] == 7
        row = _setup_row(setup_id)
        assert row.training_patients == ["P1", "P2"]
        assert row.test_patients == ["P7"]
        assert row.locked_at is not None

    def test_survival_zero_event_and_zero_time_are_complete(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            label_type="Survival",
            labels={
                "P1": {"Time": 0, "Event": 0},
                "P2": {"Time": "12", "Event": "Undefined"},
                "P3": {"Time": "5", "Event": "1"},
            },
        )
        setup_id = _make_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )

        response = self._lock(client, setup_id)

        assert response.status_code == 200, response.get_json()
        assert response.get_json()["training_patients"] == ["P1"]
        assert response.get_json()["removed_unlabelled_patients"] == 1

    def test_training_empty_after_removal_is_400_and_persists_nothing(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={"P1": {"Outcome": "Undefined"}, "P2": {"Outcome": "1"}}
        )
        setup_id = _make_setup(extraction_id, outcome_id, training=["P1"], test=["P2"])

        response = self._lock(client, setup_id)

        assert response.status_code == 400
        assert response.get_json()["details"]
        row = _setup_row(setup_id)
        assert row.locked_at is None
        assert row.training_patients == ["P1"]
        assert _row("LabelCategory", outcome_id).locked_at is None

    def test_overlap_rejected_even_if_overlapping_patient_is_unlabelled(
        self, client, db_session
    ):
        """Lists overlap -> 400 regardless of labels (the decision says 400
        when lists overlap; it doesn't exempt unlabelled patients). Lenient:
        either rejecting or silently removing the overlap is debatable, so we
        only check that a lock never ends up with overlapping lists."""
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3"],
            test=["P3", "P4"],
        )

        response = self._lock(client, setup_id)

        assert response.status_code == 400
        assert _setup_row(setup_id).locked_at is None

    def test_fulldataset_with_stale_test_list_locks_with_null_test(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": "0"},
                "P3": {"Outcome": "Undefined"},
                "Z9": {"Outcome": "1"},  # labelled but not in the extraction
            }
        )
        setup_id = _make_setup(
            extraction_id,
            outcome_id,
            data_splitting_type="fulldataset",
            training=["P3"],
            test=["P2"],
        )

        response = self._lock(client, setup_id, {extraction_id: ["P1", "P2", "P3"]})

        assert response.status_code == 200, response.get_json()
        row = _setup_row(setup_id)
        assert sorted(row.training_patients) == ["P1", "P2"]
        assert row.test_patients is None

    def test_lock_twice_keeps_first_locked_at(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )

        first = self._lock(client, setup_id)
        locked_at = _setup_row(setup_id).locked_at
        outcome_locked_at = _row("LabelCategory", outcome_id).locked_at
        second = self._lock(client, setup_id)

        assert first.status_code == 200
        assert second.status_code == 409
        assert _setup_row(setup_id).locked_at == locked_at
        assert _row("LabelCategory", outcome_id).locked_at == outcome_locked_at

    def test_lock_of_legacy_setup_already_locked_is_409(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome(), kind="legacy")
        assert self._lock(client, setup_id).status_code == 409

    def test_lock_after_outcome_switch_locks_new_outcome_only(self, client, db_session):
        extraction_id = _make_extraction()
        first = _make_outcome(name="First")
        second = _make_outcome(name="Second")
        setup_id = _make_setup(extraction_id, first, training=["P1", "P2"], test=["P3"])
        _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {"label_category_id": second},
        )

        response = self._lock(client, setup_id)

        assert response.status_code == 200
        assert _row("LabelCategory", second).locked_at is not None
        assert _row("LabelCategory", first).locked_at is None


# ===========================================================================
# Copy
# ===========================================================================


class TestCopyAudit:
    def _copy(self, client, setup_id, body, patients=None, features=None):
        with _extraction_boundary(patients, features):
            return _call(client, "POST", f"/analysis-setups/{setup_id}/copy", body)

    def test_copy_of_locked_legacy_setup_is_standard_unlocked_draft(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(
            extraction_id, outcome_id, kind="legacy", mixed_splits=True
        )
        _make_model(
            extraction_id=extraction_id, label_category_id=outcome_id, setup_id=source
        )

        response = self._copy(client, source, {"feature_extraction_id": extraction_id})

        assert response.status_code == 201
        setup = response.get_json()["setup"]
        assert setup["locked_at"] is None
        assert setup["kind"] == "standard"
        assert setup["mixed_splits"] is False
        assert setup["copied_from_setup_id"] == source
        assert setup["label_category_id"] == outcome_id
        assert setup["n_models"] == 0
        assert setup["training_patients"] == ["P1", "P2", "P3", "P4", "P5", "P6"]
        assert setup["test_patients"] == ["P7", "P8"]
        # Source untouched
        assert _setup_row(source).locked_at is not None

    def test_copy_of_fulldataset_setup_restricts_training_and_keeps_null_test(
        self, client, db_session
    ):
        source_extraction = _make_extraction()
        target_extraction = _make_extraction()
        source = _make_locked_setup(
            source_extraction,
            _make_outcome(),
            data_splitting_type="fulldataset",
            training=["P1", "P2", "P3"],
            test=None,
        )

        response = self._copy(
            client,
            source,
            {"feature_extraction_id": target_extraction},
            patients={target_extraction: ["P2", "P3", "P4", "P5"]},
        )

        assert response.status_code == 201
        data = response.get_json()
        assert data["setup"]["data_splitting_type"] == "fulldataset"
        assert data["setup"]["training_patients"] == ["P2", "P3"]
        assert data["setup"]["test_patients"] is None
        assert data["dropped_patients"] == 1
        assert data["new_patients"] == 2

    def test_include_collections_skips_collections_whose_features_all_dropped(
        self, client, db_session
    ):
        source_extraction = _make_extraction()
        target_extraction = _make_extraction()
        source = _make_locked_setup(source_extraction, _make_outcome())
        _make_collection(source_extraction, source, name="Gone", feature_ids=[RAD_GLCM])
        _make_collection(
            source_extraction, source, name="Clinical", feature_ids=[CLIN_FILE]
        )
        _make_collection(
            source_extraction,
            source,
            name="Partial",
            feature_ids=[RAD_ENERGY, CLIN_LEGACY],
        )

        response = self._copy(
            client,
            source,
            {"feature_extraction_id": target_extraction, "include_collections": True},
            features={target_extraction: [RAD_MEAN]},
        )

        assert response.status_code == 201
        data = response.get_json()
        names = sorted(c["collection"]["name"] for c in data["collections"])
        assert names == ["Clinical", "Partial"]
        assert data["dropped_features"] == 2
        assert data["setup"]["n_collections"] == 2

    @pytest.mark.parametrize("value", ["yes", 1, None, [], {"a": 1}])
    def test_include_collections_wrong_type_never_crashes(
        self, client, db_session, value
    ):
        extraction_id = _make_extraction()
        source = _make_locked_setup(extraction_id, _make_outcome())
        _make_collection(extraction_id, source)
        before = _setup_count()

        response = self._copy(
            client,
            source,
            {"feature_extraction_id": extraction_id, "include_collections": value},
            features={extraction_id: [RAD_MEAN]},
        )

        _not_5xx(response)
        if response.status_code >= 400:
            assert _setup_count() == before

    @pytest.mark.parametrize("body", [None, [], "x", {}])
    def test_garbage_body_is_4xx_and_creates_nothing(self, client, db_session, body):
        extraction_id = _make_extraction()
        source = _make_locked_setup(extraction_id, _make_outcome())

        response = self._copy(client, source, body)

        assert 400 <= response.status_code < 500
        assert _setup_count() == 1

    def test_copy_to_other_users_extraction_in_same_album_is_404(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        source = _make_locked_setup(extraction_id, _make_outcome())
        foreign = _make_extraction(user_id=OTHER_USER, album_id=ALBUM)

        response = self._copy(client, source, {"feature_extraction_id": foreign})

        _assert_not_found(response)
        assert _setup_count() == 1

    def test_copy_failing_in_kheops_boundary_leaves_no_half_setup(
        self, client, db_session
    ):
        from quantimage2_backend_common.models import AnalysisSetup, db

        extraction_id = _make_extraction()
        source = _make_locked_setup(extraction_id, _make_outcome())
        _make_collection(extraction_id, source)

        with patch(
            "service.analysis_setups.get_extraction_patients",
            return_value=list(PATIENTS),
        ), patch(
            "service.analysis_setups.get_extraction_feature_ids",
            side_effect=RuntimeError("cache down"),
        ):
            try:
                _call(
                    client,
                    "POST",
                    f"/analysis-setups/{source}/copy",
                    {
                        "feature_extraction_id": extraction_id,
                        "include_collections": True,
                    },
                )
            except RuntimeError:
                pass

        db.session.rollback()
        assert AnalysisSetup.query.count() == 1

    def test_copy_does_not_change_outcome_lock_and_new_draft_can_be_locked(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(locked=True)
        source = _make_locked_setup(extraction_id, outcome_id)

        copied = self._copy(client, source, {"feature_extraction_id": extraction_id})
        new_id = copied.get_json()["setup"]["id"]
        with _extraction_boundary():
            locked = _call(client, "POST", f"/analysis-setups/{new_id}/lock")

        assert locked.status_code == 200


# ===========================================================================
# Delete: cascade, files, outcome reuse
# ===========================================================================


class TestDeleteAudit:
    def test_delete_with_fk_on_keeps_copies_and_nulls_their_source(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(extraction_id, outcome_id)
        with _extraction_boundary():
            copy_id = _call(
                client,
                "POST",
                f"/analysis-setups/{source}/copy",
                {"feature_extraction_id": extraction_id},
            ).get_json()["setup"]["id"]

        with _foreign_keys_on():
            response = _call(client, "DELETE", f"/analysis-setups/{source}")

        assert response.status_code == 200
        row = _setup_row(copy_id)
        assert row is not None
        assert row.copied_from_setup_id is None

    def test_delete_draft_then_outcome_can_be_deleted(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        assert _call(client, "DELETE", f"/labels/{outcome_id}").status_code == 409
        assert _call(client, "DELETE", f"/analysis-setups/{setup_id}").status_code == (
            200
        )
        response = _call(client, "DELETE", f"/labels/{outcome_id}")

        assert response.status_code == 200
        assert _row("LabelCategory", outcome_id) is None

    def _lock_new(self, client, extraction_id, outcome_id):
        setup_id = _make_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )
        with _extraction_boundary():
            assert (
                _call(client, "POST", f"/analysis-setups/{setup_id}/lock").status_code
                == 200
            )
        return setup_id

    def test_deleting_only_locked_setup_unlocks_outcome(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = self._lock_new(client, extraction_id, outcome_id)
        assert _row("LabelCategory", outcome_id).locked_at is not None

        assert _call(client, "DELETE", f"/analysis-setups/{setup_id}").status_code == (
            200
        )

        assert _row("LabelCategory", outcome_id).locked_at is None
        saved = _call(
            client,
            "POST",
            f"/labels/{outcome_id}",
            {"label_map": {"P1": {"Outcome": "0"}}, "pos_label": "1"},
        )
        assert saved.status_code == 200
        deleted = _call(client, "DELETE", f"/labels/{outcome_id}")
        assert deleted.status_code == 200
        assert _row("LabelCategory", outcome_id) is None

    def test_other_locked_setup_keeps_outcome_locked(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        first = self._lock_new(client, extraction_id, outcome_id)
        self._lock_new(client, extraction_id, outcome_id)

        _call(client, "DELETE", f"/analysis-setups/{first}")

        assert _row("LabelCategory", outcome_id).locked_at is not None
        saved = _call(
            client,
            "POST",
            f"/labels/{outcome_id}",
            {"label_map": {"P1": {"Outcome": "0"}}, "pos_label": "1"},
        )
        assert saved.status_code == 409

    def test_draft_reference_does_not_keep_lock_but_blocks_outcome_delete(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        locked = self._lock_new(client, extraction_id, outcome_id)
        _make_setup(extraction_id, outcome_id)  # draft still referencing it

        _call(client, "DELETE", f"/analysis-setups/{locked}")

        assert _row("LabelCategory", outcome_id).locked_at is None
        saved = _call(
            client,
            "POST",
            f"/labels/{outcome_id}",
            {"label_map": {"P1": {"Outcome": "0"}}, "pos_label": "1"},
        )
        assert saved.status_code == 200
        assert _call(client, "DELETE", f"/labels/{outcome_id}").status_code == 409
        assert _row("LabelCategory", outcome_id) is not None

    def test_delete_counts_and_removes_cross_setup_models_of_its_collections(
        self, client, db_session, tmp_path
    ):
        from quantimage2_backend_common.models import Model

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        unassigned = _make_setup(extraction_id, None, kind="unassigned")
        c = _make_collection(extraction_id, setup_id)
        own_file = tmp_path / "own.joblib"
        cross_file = tmp_path / "cross.joblib"
        own_file.write_bytes(b"m")
        cross_file.write_bytes(b"m")
        own = _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=setup_id,
            collection_id=c,
            model_path=str(own_file),
        )
        cross = _make_model(
            extraction_id=extraction_id,
            label_category_id=None,
            setup_id=unassigned,
            collection_id=c,
            model_path=str(cross_file),
        )

        with _foreign_keys_on():
            response = _call(client, "DELETE", f"/analysis-setups/{setup_id}")

        assert response.status_code == 200
        assert response.get_json() == {"deleted": {"collections": 1, "models": 2}}
        assert Model.query.filter(Model.id.in_([own, cross])).count() == 0
        assert not own_file.exists()
        assert not cross_file.exists()
        assert _setup_row(unassigned) is not None

    def test_delete_then_outcome_reused_by_new_setup(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)
        _call(client, "DELETE", f"/analysis-setups/{setup_id}")

        response = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "Again", "label_category_id": outcome_id},
        )

        assert response.status_code == 201

    def test_delete_twice_is_404(self, client, db_session):
        setup_id = _make_setup(_make_extraction(), _make_outcome())
        assert _call(client, "DELETE", f"/analysis-setups/{setup_id}").status_code == (
            200
        )
        _assert_not_found(_call(client, "DELETE", f"/analysis-setups/{setup_id}"))

    def test_delete_unassigned_setup_removes_its_collections(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_setup(extraction_id, None, kind="unassigned")
        c = _make_collection(extraction_id, setup_id)

        with _foreign_keys_on():
            response = _call(client, "DELETE", f"/analysis-setups/{setup_id}")

        assert response.status_code == 200
        assert response.get_json() == {"deleted": {"collections": 1, "models": 0}}
        assert _row("FeatureCollection", c) is None

    def test_deleting_extraction_cascades_to_setups(self, client, db_session):
        from quantimage2_backend_common.models import FeatureExtraction, db

        extraction_id = _make_extraction()
        setup_id = _make_setup(extraction_id, _make_outcome())

        with _foreign_keys_on():
            db.session.execute(
                FeatureExtraction.__table__.delete().where(
                    FeatureExtraction.__table__.c.id == extraction_id
                )
            )
            db.session.commit()

        assert _setup_row(setup_id) is None


# ===========================================================================
# Labels
# ===========================================================================


class TestLabelsAudit:
    def _labels_body(self):
        return {"label_map": {"P1": {"Outcome": "1"}}, "pos_label": "1"}

    def test_saving_labels_with_only_draft_setup_is_allowed(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        _make_setup(extraction_id, outcome_id)
        body = self._labels_body()

        response = _call(client, "POST", f"/labels/{outcome_id}", body)

        assert response.status_code == 200

    def test_lock_then_saving_labels_is_409(self, client, db_session):
        from quantimage2_backend_common.models import Label

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )
        with _extraction_boundary():
            assert (
                _call(client, "POST", f"/analysis-setups/{setup_id}/lock").status_code
                == 200
            )
        before = sorted(
            (l.patient_id, l.label_content["Outcome"])
            for l in Label.find_by_label_category(outcome_id)
        )
        body = self._labels_body()

        response = _call(client, "POST", f"/labels/{outcome_id}", body)

        assert response.status_code == 409
        after = sorted(
            (l.patient_id, l.label_content["Outcome"])
            for l in Label.find_by_label_category(outcome_id)
        )
        assert after == before

    def test_unknown_outcome_is_404_for_every_write(self, client, db_session):
        for method in ("POST", "PATCH", "DELETE"):
            body = (
                {"label_map": {}, "pos_label": None}
                if method == "POST"
                else {"name": "x"}
            )
            response = _call(client, method, "/labels/99999", body)
            assert response.status_code == 404, method


# ===========================================================================
# Collections
# ===========================================================================


class TestCollectionsAudit:
    def test_create_in_locked_legacy_setup_is_allowed(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome(), kind="legacy")

        response = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, setup_id),
        )

        assert response.status_code in (200, 201)
        assert response.get_json()["collection"]["setup_id"] == setup_id

    def test_create_with_setup_of_other_users_extraction_id_is_rejected(
        self, client, db_session
    ):
        """Own setup but body extraction belongs to someone else."""
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        foreign_extraction = _make_extraction(user_id=OTHER_USER)
        setup_id = _make_locked_setup(extraction_id, _make_outcome())

        response = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(foreign_extraction, setup_id),
        )

        assert response.status_code in (400, 404)
        assert FeatureCollection.query.count() == 0

    def test_create_with_missing_fields_never_crashes(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())

        response = _call(
            client, "POST", "/feature-collections/new", {"setupID": setup_id}
        )

        _not_5xx(response)

    def test_dedupe_in_same_setup_ignores_body_split(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        body_a = _new_collection_body(extraction_id, setup_id)
        body_b = {
            **body_a,
            "dataSplittingType": "fulldataset",
            "trainingPatients": ["X1"],
            "testPatients": None,
        }

        a = _call(client, "POST", "/feature-collections/new", body_a).get_json()
        b = _call(client, "POST", "/feature-collections/new", body_b).get_json()

        assert a["collection"]["id"] == b["collection"]["id"]
        assert FeatureCollection.query.count() == 1

    def test_list_of_other_users_extraction_is_404(self, client, db_session):
        foreign = _make_extraction(user_id=OTHER_USER)
        setup_id = _make_locked_setup(
            foreign, _make_outcome(user_id=OTHER_USER), user_id=OTHER_USER
        )
        _make_collection(foreign, setup_id)

        response = _call(client, "GET", f"/feature-collections/extraction/{foreign}")

        assert response.status_code == 404

    def test_list_filter_with_setup_without_collections_is_empty(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        s1 = _make_locked_setup(extraction_id, _make_outcome())
        s2 = _make_locked_setup(extraction_id, _make_outcome(name="B"))
        _make_collection(extraction_id, s1)

        response = _call(
            client,
            "GET",
            f"/feature-collections/extraction/{extraction_id}?setup_id={s2}",
        )

        assert response.status_code == 200
        assert response.get_json() == []

    def test_delete_other_users_collection_is_404_and_kept(self, client, db_session):
        """Security considerations: every changed route checks collection
        ownership through the extraction (DELETE shares the PATCH route)."""
        foreign = _make_extraction(user_id=OTHER_USER)
        setup_id = _make_locked_setup(
            foreign, _make_outcome(user_id=OTHER_USER), user_id=OTHER_USER
        )
        c = _make_collection(foreign, setup_id)

        response = _call(client, "DELETE", f"/feature-collections/{c}")

        assert response.status_code == 404
        assert _row("FeatureCollection", c) is not None

    def test_get_other_users_collection_is_404(self, client, db_session):
        foreign = _make_extraction(user_id=OTHER_USER)
        setup_id = _make_locked_setup(
            foreign, _make_outcome(user_id=OTHER_USER), user_id=OTHER_USER
        )
        c = _make_collection(foreign, setup_id)

        response = _call(client, "GET", f"/feature-collections/{c}")

        assert response.status_code == 404

    def test_copy_into_legacy_locked_setup_is_allowed_and_models_not_copied(
        self, client, db_session
    ):
        from quantimage2_backend_common.models import Model

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(extraction_id, outcome_id)
        target = _make_locked_setup(extraction_id, outcome_id, kind="legacy")
        c = _make_collection(extraction_id, source, name="Sel")
        _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=source,
            collection_id=c,
        )

        response = _call(
            client, "POST", f"/feature-collections/{c}/copy", {"setup_id": target}
        )

        assert response.status_code == 201
        data = response.get_json()["collection"]
        assert data["setup_id"] == target
        assert data["name"] == "Sel (copy)"
        assert Model.query.filter_by(feature_collection_id=data["id"]).count() == 0

    @pytest.mark.parametrize("body", [None, {}, {"setup_id": None}, {"setup_id": "x"}])
    def test_copy_with_missing_setup_is_4xx_and_creates_nothing(
        self, client, db_session, body
    ):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        source = _make_locked_setup(extraction_id, _make_outcome())
        c = _make_collection(extraction_id, source)

        response = _call(client, "POST", f"/feature-collections/{c}/copy", body)

        assert 400 <= response.status_code < 500
        assert FeatureCollection.query.count() == 1

    def test_patch_name_only_on_locked_setup_collection_keeps_setup_split(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        c = _make_collection(extraction_id, setup_id, name="Old")

        response = _call(client, "PATCH", f"/feature-collections/{c}", {"name": "New"})

        assert response.status_code == 200
        row = _row("FeatureCollection", c)
        assert row.name == "New"
        assert row.setup_id == setup_id

    def test_patch_null_body_never_crashes(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        c = _make_collection(extraction_id, setup_id, name="Keep")

        response = _call(client, "PATCH", f"/feature-collections/{c}", [])

        _not_5xx(response)
        assert _row("FeatureCollection", c).name == "Keep"


# ===========================================================================
# Training
# ===========================================================================


class TestTrainingAudit:
    def test_legacy_locked_setup_can_train(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(
            extraction_id, _make_outcome(), kind="legacy", mixed_splits=True
        )

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id)
        )

        assert response.status_code == 200
        assert train_mock.call_args.kwargs["setup_id"] == setup_id

    def test_collection_of_unassigned_setup_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        unassigned = _make_setup(extraction_id, None, kind="unassigned")
        c = _make_collection(extraction_id, unassigned)

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id, c)
        )

        assert response.status_code == 400
        train_mock.assert_not_called()

    def test_collection_without_setup_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        c = _make_collection(extraction_id, None)

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id, c)
        )

        assert response.status_code == 400
        train_mock.assert_not_called()

    def test_missing_extraction_id_is_4xx(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        body = _train_body(extraction_id, setup_id)
        del body["extraction-id"]

        response, train_mock = _train(client, ALBUM, body)

        assert 400 <= response.status_code < 500
        train_mock.assert_not_called()

    def test_ground_truth_excludes_incomplete_labels_and_ignores_body(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": "0"},
                "P3": {"Outcome": "1"},
            }
        )
        setup_id = _make_locked_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )
        body = _train_body(
            extraction_id,
            setup_id,
            labels=[["P1", "0"], ["P2", "1"], ["P3", "0"]],
        )

        response, train_mock = _train(client, ALBUM, body)

        assert response.status_code == 200
        gt = {row[0]: list(row[1:]) for row in train_mock.call_args.kwargs["gt"]}
        assert gt == {"P1": ["1"], "P2": ["0"], "P3": ["1"]}

    def test_training_with_string_setup_id_uses_same_setup(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, str(setup_id))
        )

        _not_5xx(response)
        if response.status_code == 200:
            assert train_mock.call_args.kwargs["setup_id"] == setup_id
            assert (
                response.get_json()["training-id"]
                == f"train_{extraction_id}_s{setup_id}"
            )

    def test_draft_then_locked_setup_trains(self, client, db_session):
        """Full flow: create -> patch -> lock -> collection -> train."""
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        created = _call(
            client,
            "POST",
            f"/analysis-setups/extraction/{extraction_id}",
            {"name": "Flow", "label_category_id": outcome_id},
        ).get_json()
        setup_id = created["id"]
        _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            {
                "train_test_split_type": "manual",
                "training_patients": ["P1", "P2", "P3"],
                "test_patients": ["P4"],
            },
        )
        draft_train, _ = _train(client, ALBUM, _train_body(extraction_id, setup_id))
        with _extraction_boundary():
            _call(client, "POST", f"/analysis-setups/{setup_id}/lock")
        collection = _call(
            client,
            "POST",
            "/feature-collections/new",
            _new_collection_body(extraction_id, setup_id),
        ).get_json()["collection"]

        response, train_mock = _train(
            client, ALBUM, _train_body(extraction_id, setup_id, collection["id"])
        )

        assert draft_train.status_code == 409
        assert response.status_code == 200
        kwargs = train_mock.call_args.kwargs
        assert kwargs["training_patients"] == ["P1", "P2", "P3"]
        assert kwargs["test_patients"] == ["P4"]
        assert kwargs["train_test_splitting_type"] == "manual"
        assert collection["training_patients"] == ["P1", "P2", "P3"]
        assert collection["test_patients"] == ["P4"]


# ===========================================================================
# Compare / plots
# ===========================================================================


class TestCompareAudit:
    def _setup(self):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        s = _make_locked_setup(
            extraction_id,
            outcome_id,
            training=["P1", "P2", "P3", "P4", "P5", "P6"],
            test=["P7", "P8", "P9", "P10"],
        )
        return extraction_id, outcome_id, s

    def test_model_without_setup_mixed_with_setup_model_is_400(
        self, client, db_session
    ):
        extraction_id, outcome_id, s = self._setup()
        a = _classification_model(extraction_id, outcome_id, s)
        b = _classification_model(extraction_id, outcome_id, None)

        response = _call(client, "POST", "/models/compare-data", {"model_ids": [a, b]})

        assert response.status_code == 400
        assert response.get_json() == {"error": DIFFERENT_SETUPS_ERROR}

    def test_string_model_ids_still_checked(self, client, db_session):
        extraction_id, outcome_id, s = self._setup()
        _, _, s2 = self._setup()
        a = _classification_model(extraction_id, outcome_id, s)
        b = _classification_model(extraction_id, outcome_id, s2)

        response = _call(
            client, "POST", "/models/compare-data", {"model_ids": [str(a), str(b)]}
        )

        assert response.status_code == 400

    def test_other_users_model_first_in_list_is_404(self, client, db_session):
        extraction_id, outcome_id, s = self._setup()
        mine = _classification_model(extraction_id, outcome_id, s)
        theirs = _classification_model(extraction_id, outcome_id, s, user_id=OTHER_USER)

        for url in ("/models/compare", "/models/compare-data"):
            response = _call(client, "POST", url, {"model_ids": [theirs, mine]})
            assert response.status_code == 404, url

    def test_duplicate_ids_are_not_treated_as_different_setups(
        self, client, db_session
    ):
        extraction_id, outcome_id, s = self._setup()
        a = _classification_model(extraction_id, outcome_id, s)

        # ROC rather than compare: the permutation-test compare crashes on
        # duplicate IDs independently of setups (pre-existing, see report)
        response = _call(
            client,
            "POST",
            f"/models/{a}/roc-curve-test-data",
            {"model_ids": [a, a]},
        )

        assert response.status_code not in (400, 404)

    def test_empty_list_never_crashes(self, client, db_session):
        response = _call(client, "POST", "/models/compare-data", {"model_ids": []})
        _not_5xx(response)

    def test_warning_is_order_insensitive_and_ignores_fulldataset_patients(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        tt = _make_locked_setup(
            extraction_id,
            outcome_id,
            kind="legacy",
            mixed_splits=True,
            training=["P1", "P2", "P3", "P4", "P5", "P6"],
            test=["P7", "P8", "P9", "P10"],
        )
        same_reordered = _classification_model(
            extraction_id,
            outcome_id,
            tt,
            training=("P6", "P5", "P4", "P3", "P2", "P1"),
            test=("P10", "P9", "P8", "P7"),
        )
        moved = _classification_model(
            extraction_id,
            outcome_id,
            tt,
            training=("P1", "P2", "P3", "P4", "P5", "P7"),
            test=("P6", "P8", "P9", "P10"),
        )

        response = _call(
            client,
            "POST",
            "/models/compare-data",
            {"model_ids": [same_reordered, moved]},
        )

        assert response.status_code == 200, response.get_json()
        assert response.get_json()["warnings"] == {"different_split_model_ids": [moved]}

    def test_fulldataset_models_with_other_patients_are_not_flagged(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        fd = _make_locked_setup(
            extraction_id,
            outcome_id,
            kind="legacy",
            data_splitting_type="fulldataset",
            training=["P1", "P2", "P3"],
            test=None,
        )
        a = _classification_model(
            extraction_id,
            outcome_id,
            fd,
            data_splitting_type="fulldataset",
            training=("P1", "P2"),
            test=None,
        )
        b = _classification_model(
            extraction_id,
            outcome_id,
            fd,
            data_splitting_type="fulldataset",
            training=("P1", "P2", "P3", "P4"),
            test=None,
        )

        response = _call(client, "POST", "/models/compare-data", {"model_ids": [a, b]})

        _not_5xx(response)
        if response.status_code == 200:
            assert response.get_json()["warnings"]["different_split_model_ids"] == []

    def test_models_listing_garbage_setup_filter_never_crashes(
        self, client, db_session
    ):
        response = _call(client, "GET", f"/models/{ALBUM}?setup_id=abc")
        _not_5xx(response)


# ===========================================================================
# FDR / feature-details / summary
# ===========================================================================


class TestConsumersAudit:
    def test_fdr_with_setup_uses_db_labels_of_setup_outcome(self, client, db_session):
        """'use the setup's outcome' — an outcome is the category *and its
        labels* (issue Goal). Body labels (possibly of another outcome or
        tampered) must not reach the screening when setup_id is given."""
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": "0"},
                "P3": {"Outcome": "1"},
            }
        )
        setup_id = _make_locked_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )
        body = _fdr_body(extraction_id, outcome_id, setup_id)
        body["labels"] = [["P1", "0"], ["P2", "1"], ["X1", "1"]]

        with patch("routes.FDR.compute_fdr", return_value=[]) as compute:
            response = _call(client, "POST", "/fdr/simpleFDR", body)

        assert response.status_code == 200
        gt = _bind_compute_fdr(compute.call_args)["gt"]
        rows = {row[0]: list(row[1:]) for row in gt}
        assert "X1" not in rows
        assert rows.get("P1") == ["1"]
        assert rows.get("P2") == ["0"]

    def test_fdr_setup_of_other_own_extraction_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        other_extraction = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(other_extraction, outcome_id)

        with patch("routes.FDR.compute_fdr", return_value=[]) as compute:
            response = _call(
                client,
                "POST",
                "/fdr/simpleFDR",
                _fdr_body(extraction_id, outcome_id, setup_id),
            )

        assert response.status_code in (400, 404)
        compute.assert_not_called()

    def test_fdr_collection_of_other_setup_is_rejected(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        s1 = _make_locked_setup(extraction_id, outcome_id)
        s2 = _make_locked_setup(extraction_id, outcome_id)
        c = _make_collection(extraction_id, s2)
        body = _fdr_body(extraction_id, outcome_id, s1)
        body["collection_id"] = c

        with patch("routes.FDR.compute_fdr", return_value=[]) as compute:
            response = _call(client, "POST", "/fdr/simpleFDR", body)

        assert response.status_code == 400
        compute.assert_not_called()

    def test_summary_setup_of_other_own_extraction_is_404(self, client, db_session):
        extraction_id = _make_extraction()
        other_extraction = _make_extraction()
        setup_id = _make_locked_setup(other_extraction, _make_outcome())

        response = _call(
            client,
            "GET",
            f"/extractions/{extraction_id}/summary?setup_id={setup_id}",
        )

        assert response.status_code == 404

    @pytest.mark.parametrize("value", ["abc", "", "-1"])
    def test_summary_garbage_setup_id_is_404(self, client, db_session, value):
        extraction_id = _make_extraction()
        response = _call(
            client, "GET", f"/extractions/{extraction_id}/summary?setup_id={value}"
        )
        assert response.status_code == 404


# ===========================================================================
# Review fixes (follow-up)
# ===========================================================================


class TestReviewFixes:
    def test_training_album_of_other_album_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        body = _train_body(
            extraction_id, setup_id, album={"album_id": OTHER_ALBUM, "name": "X"}
        )

        response, train_mock = _train(client, ALBUM, body)

        assert response.status_code == 400
        assert response.get_json() == {
            "error": "Album does not match the feature extraction"
        }
        train_mock.assert_not_called()

    @pytest.mark.parametrize("album", [None, "alb-setups", [ALBUM], 5])
    def test_training_non_dict_album_is_400(self, client, db_session, album):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        body = _train_body(extraction_id, setup_id, album=album)

        response, train_mock = _train(client, ALBUM, body)

        assert response.status_code == 400
        train_mock.assert_not_called()

    def _fdr(self, client, body):
        with patch("routes.FDR.compute_fdr", return_value=[]) as compute:
            response = _call(client, "POST", "/fdr/simpleFDR", body)
        return response, compute

    def test_fdr_with_setup_needs_no_body_patients_or_labels(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(
            extraction_id, outcome_id, training=["P1", "P2"], test=["P3"]
        )
        body = _fdr_body(extraction_id, outcome_id, setup_id)
        del body["training_patients"]
        del body["labels"]

        response, compute = self._fdr(client, body)

        assert response.status_code == 200
        args = _bind_compute_fdr(compute.call_args)
        assert sorted(args["training_patients"]) == ["P1", "P2"]
        assert sorted(row[0] for row in args["gt"]) == ["P1", "P2"]

    @pytest.mark.parametrize("missing", ["training_patients", "labels"])
    def test_fdr_without_setup_missing_field_is_400(self, client, db_session, missing):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        body = _fdr_body(extraction_id, outcome_id)
        del body[missing]

        response, compute = self._fdr(client, body)

        assert response.status_code == 400
        compute.assert_not_called()

    def test_fdr_draft_with_empty_training_uses_all_labelled_patients(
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
        setup_id = _make_setup(extraction_id, outcome_id, training=[], test=[])

        response, compute = self._fdr(
            client, _fdr_body(extraction_id, outcome_id, setup_id)
        )

        assert response.status_code == 200
        args = _bind_compute_fdr(compute.call_args)
        rows = {row[0]: list(row[1:]) for row in args["gt"]}
        assert rows == {"P1": ["1"], "P2": ["0"]}
        assert sorted(args["training_patients"]) == ["P1", "P2"]

    def test_feature_details_draft_with_empty_training_uses_all_labels(
        self, client, db_session
    ):
        from tests.test_analysis_setups import TestFeatureDetailsWithSetup

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id, training=[], test=[])

        response, chart = TestFeatureDetailsWithSetup()._get(
            client,
            f"/extractions/{extraction_id}/feature-details?setup_id={setup_id}",
        )

        assert response.status_code == 200
        _, label_category, labels = chart.call_args.args[:3]
        assert label_category.id == outcome_id
        assert len(labels) == len(PATIENTS)

    def test_lock_syncs_collections_split_columns(self, client, db_session):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        outcome_id = _make_outcome(
            labels={
                "P1": {"Outcome": "1"},
                "P2": {"Outcome": "0"},
                "P3": {"Outcome": "1"},
                "P4": {"Outcome": "Undefined"},
            }
        )
        source = _make_locked_setup(
            extraction_id,
            outcome_id,
            train_test_split_type="manual",
            training=["P1", "P2", "P4"],
            test=["P3"],
        )
        _make_collection(extraction_id, source, feature_ids=[RAD_MEAN])
        with _extraction_boundary(features_by_extraction={extraction_id: [RAD_MEAN]}):
            copied = _call(
                client,
                "POST",
                f"/analysis-setups/{source}/copy",
                {"feature_extraction_id": extraction_id, "include_collections": True},
            )
        assert copied.status_code == 201
        draft = copied.get_json()["setup"]["id"]

        with _extraction_boundary():
            locked = _call(client, "POST", f"/analysis-setups/{draft}/lock")

        assert locked.status_code == 200
        assert locked.get_json()["removed_unlabelled_patients"] == 1
        row = _setup_row(draft)
        assert row.training_patients == ["P1", "P2"]
        [collection] = FeatureCollection.query.filter_by(setup_id=draft).all()
        assert collection.data_splitting_type == row.data_splitting_type
        assert collection.train_test_split_type == row.train_test_split_type
        assert collection.training_patients == row.training_patients
        assert collection.test_patients == row.test_patients

    def test_copy_setup_with_max_length_name(self, client, db_session):
        extraction_id = _make_extraction()
        source = _make_locked_setup(extraction_id, _make_outcome(), name="N" * 255)

        with _extraction_boundary():
            response = _call(
                client,
                "POST",
                f"/analysis-setups/{source}/copy",
                {"feature_extraction_id": extraction_id},
            )

        assert response.status_code == 201
        name = response.get_json()["setup"]["name"]
        assert len(name) <= 255
        assert name.endswith(" (copy)")

    def test_copy_collection_with_max_length_name(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        source = _make_locked_setup(extraction_id, outcome_id)
        target = _make_locked_setup(extraction_id, outcome_id)
        c = _make_collection(extraction_id, source, name="C" * 255)

        response = _call(
            client, "POST", f"/feature-collections/{c}/copy", {"setup_id": target}
        )

        assert response.status_code == 201
        name = response.get_json()["collection"]["name"]
        assert len(name) <= 255
        assert name.endswith(" (copy)")

    def test_models_listing_garbage_setup_filter_is_400(self, client, db_session):
        response = _call(client, "GET", f"/models/{ALBUM}?setup_id=abc")
        assert response.status_code == 400

    def test_collections_listing_garbage_setup_filter_is_400(self, client, db_session):
        extraction_id = _make_extraction()
        response = _call(
            client,
            "GET",
            f"/feature-collections/extraction/{extraction_id}?setup_id=abc",
        )
        assert response.status_code == 400

    @pytest.mark.parametrize("body", [[], "x", 5, [{"name": "y"}]])
    def test_patch_collection_non_object_body_is_400(self, client, db_session, body):
        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        c = _make_collection(extraction_id, setup_id, name="Keep")

        response = _call(client, "PATCH", f"/feature-collections/{c}", body)

        assert response.status_code == 400
        assert _row("FeatureCollection", c).name == "Keep"

    @pytest.mark.parametrize("body", [[], "x", 5])
    def test_copy_collection_non_object_body_is_400(self, client, db_session, body):
        from quantimage2_backend_common.models import FeatureCollection

        extraction_id = _make_extraction()
        setup_id = _make_locked_setup(extraction_id, _make_outcome())
        c = _make_collection(extraction_id, setup_id)

        response = _call(client, "POST", f"/feature-collections/{c}/copy", body)

        assert response.status_code == 400
        assert FeatureCollection.query.count() == 1
