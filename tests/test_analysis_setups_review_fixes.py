"""Extra tests for fixes from the light re-review of #61 (analysis setups)."""

import pytest

from tests.test_analysis_setups import (
    _call,
    _foreign_keys_on,
    _make_collection,
    _make_extraction,
    _make_locked_setup,
    _make_outcome,
)


def _outcome_locked_at(outcome_id):
    from quantimage2_backend_common.models import LabelCategory, db

    db.session.expire_all()
    return db.session.get(LabelCategory, outcome_id).locked_at


class TestCancelExtractionUnlocksOutcome:
    def test_cancel_extraction_with_locked_setup_unlocks_its_outcome(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(locked=True)
        _make_locked_setup(extraction_id, outcome_id)

        with _foreign_keys_on():
            response = _call(
                client, "POST", f"/extractions/{extraction_id}/cancel", body={}
            )

        assert response.status_code == 200
        assert _outcome_locked_at(outcome_id) is None

    def test_cancel_keeps_outcome_locked_when_another_extraction_uses_it(
        self, client, db_session
    ):
        extraction_id = _make_extraction()
        other_extraction_id = _make_extraction()
        outcome_id = _make_outcome(locked=True)
        _make_locked_setup(extraction_id, outcome_id)
        _make_locked_setup(other_extraction_id, outcome_id)

        with _foreign_keys_on():
            response = _call(
                client, "POST", f"/extractions/{extraction_id}/cancel", body={}
            )

        assert response.status_code == 200
        assert _outcome_locked_at(outcome_id) is not None


class TestCollectionPatchValidation:
    @pytest.mark.parametrize(
        "changes",
        [
            {"name": None},
            {"name": ""},
            {"name": "   "},
            {"name": 5},
            {"name": "x" * 256},
            {"feature_ids": "PT‑GTV‑original_firstorder_Mean"},
            {"feature_ids": [1, 2]},
            {"feature_ids": None},
        ],
    )
    def test_invalid_values_are_400_and_change_nothing(
        self, client, db_session, changes
    ):
        from quantimage2_backend_common.models import FeatureCollection, db

        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        collection_id = _make_collection(extraction_id, setup_id, name="Keep")

        response = _call(
            client, "PATCH", f"/feature-collections/{collection_id}", body=changes
        )

        assert response.status_code == 400
        assert "error" in response.get_json()
        db.session.expire_all()
        assert db.session.get(FeatureCollection, collection_id).name == "Keep"

    def test_valid_rename_still_works(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_locked_setup(extraction_id, outcome_id)
        collection_id = _make_collection(extraction_id, setup_id, name="Old")

        response = _call(
            client,
            "PATCH",
            f"/feature-collections/{collection_id}",
            body={"name": "New"},
        )

        assert response.status_code == 200
        assert response.get_json()["collection"]["name"] == "New"
