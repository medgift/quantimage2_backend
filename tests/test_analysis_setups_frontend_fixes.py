"""Fixes requested by the frontend end-to-end test of #61 (analysis setups)."""

import datetime

import pytest

from tests.test_analysis_setups import (
    _call,
    _make_extraction,
    _make_outcome,
    _make_setup,
)


class TestTimestampsCarryUtcOffset:
    def test_serialize_naive_datetime_as_utc(self):
        from quantimage2_backend_common.models import BaseModel

        value = BaseModel._serialize_dt(datetime.datetime(2026, 11, 30, 15, 24, 5))

        assert value == "2026-11-30T15:24:05+00:00"
        parsed = datetime.datetime.fromisoformat(value)
        assert parsed.utcoffset() == datetime.timedelta(0)

    def test_serialize_aware_datetime_converts_to_utc(self):
        from quantimage2_backend_common.models import BaseModel

        cet = datetime.timezone(datetime.timedelta(hours=1))
        value = BaseModel._serialize_dt(
            datetime.datetime(2026, 11, 30, 16, 24, tzinfo=cet)
        )

        assert value == "2026-11-30T15:24:00+00:00"

    def test_serialize_none(self):
        from quantimage2_backend_common.models import BaseModel

        assert BaseModel._serialize_dt(None) is None

    def test_locked_setup_timestamps_in_api_carry_offset(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(
            extraction_id, outcome_id, locked=True, training=["P1"], test=["P2"]
        )

        response = _call(client, "GET", f"/analysis-setups/{setup_id}")

        assert response.status_code == 200
        data = response.get_json()
        for key in ("created_at", "updated_at", "locked_at"):
            parsed = datetime.datetime.fromisoformat(data[key])
            assert parsed.utcoffset() == datetime.timedelta(0), key


class TestClearingSplitResetsSplitType:
    def _manual_draft(self):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        return _make_setup(
            extraction_id,
            outcome_id,
            train_test_split_type="manual",
            training=["P1", "P2", "P3"],
            test=["P4"],
        )

    def test_clearing_both_lists_resets_manual_to_automatic(self, client, db_session):
        setup_id = self._manual_draft()

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            body={"training_patients": None, "test_patients": None},
        )

        assert response.status_code == 200
        data = response.get_json()
        assert data["training_patients"] is None
        assert data["test_patients"] is None
        assert data["train_test_split_type"] == "automatic"

    def test_explicit_split_type_wins(self, client, db_session):
        setup_id = self._manual_draft()

        response = _call(
            client,
            "PATCH",
            f"/analysis-setups/{setup_id}",
            body={
                "training_patients": None,
                "test_patients": None,
                "train_test_split_type": "manual",
            },
        )

        assert response.status_code == 200
        assert response.get_json()["train_test_split_type"] == "manual"

    @pytest.mark.parametrize(
        "body",
        [
            {"training_patients": None},
            {"test_patients": None},
            {"training_patients": ["P1", "P2"], "test_patients": ["P3"]},
            {"name": "Renamed"},
        ],
    )
    def test_other_patches_keep_manual(self, client, db_session, body):
        setup_id = self._manual_draft()

        response = _call(client, "PATCH", f"/analysis-setups/{setup_id}", body=body)

        assert response.status_code == 200
        assert response.get_json()["train_test_split_type"] == "manual"


class TestDeleteOutcomeNamesSetups:
    def test_409_names_the_setups_using_the_outcome(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        _make_setup(extraction_id, outcome_id, name="Zeta draft")
        _make_setup(
            extraction_id,
            outcome_id,
            name="Alpha locked",
            locked=True,
            training=["P1"],
            test=["P2"],
        )

        response = _call(client, "DELETE", f"/labels/{outcome_id}")

        assert response.status_code == 409
        assert response.get_json()["error"] == (
            "Outcome is used by analysis setup(s): Alpha locked, Zeta draft"
        )
