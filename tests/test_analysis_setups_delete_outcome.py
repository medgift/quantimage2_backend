"""DELETE /analysis-setups/<id>?delete_outcome=true: also deletes the setup's
outcome (and its labels) when no other setup uses it."""

import pytest

from tests.test_analysis_setups import (
    _call,
    _make_extraction,
    _make_model,
    _make_outcome,
    _make_setup,
    _row,
)

OTHER_USER = "other-user"


def _label_count(outcome_id):
    from quantimage2_backend_common.models import Label

    return Label.query.filter_by(label_category_id=outcome_id).count()


class TestDeleteSetupWithOutcome:
    def test_without_flag_the_outcome_is_kept(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(client, "DELETE", f"/analysis-setups/{setup_id}")

        assert response.status_code == 200
        assert "outcome" not in response.get_json()["deleted"]
        assert _row("LabelCategory", outcome_id) is not None

    @pytest.mark.parametrize("flag", ["true", "1"])
    def test_unused_outcome_is_deleted_with_its_labels(self, client, db_session, flag):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome(labels={"P1": {"Outcome": "1"}})
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(
            client, "DELETE", f"/analysis-setups/{setup_id}?delete_outcome={flag}"
        )

        assert response.status_code == 200
        assert response.get_json()["deleted"]["outcome"] is True
        assert _row("AnalysisSetup", setup_id) is None
        assert _row("LabelCategory", outcome_id) is None
        assert _label_count(outcome_id) == 0

    def test_false_flag_keeps_the_outcome(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(
            client, "DELETE", f"/analysis-setups/{setup_id}?delete_outcome=false"
        )

        assert response.status_code == 200
        assert "outcome" not in response.get_json()["deleted"]
        assert _row("LabelCategory", outcome_id) is not None

    def test_outcome_used_by_another_setup_is_kept(self, client, db_session):
        extraction_id = _make_extraction()
        other_extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)
        other = _make_setup(other_extraction_id, outcome_id, name="Other")

        response = _call(
            client, "DELETE", f"/analysis-setups/{setup_id}?delete_outcome=true"
        )

        assert response.status_code == 200
        assert response.get_json()["deleted"]["outcome"] is False
        assert _row("LabelCategory", outcome_id) is not None
        assert _row("AnalysisSetup", other) is not None

    def test_outcome_used_by_a_model_of_another_setup_is_kept(self, client, db_session):
        # model.label_category_id cascades: deleting the outcome would delete it
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)
        unassigned = _make_setup(extraction_id, None, kind="unassigned")
        model_id = _make_model(
            extraction_id=extraction_id,
            label_category_id=outcome_id,
            setup_id=unassigned,
        )

        response = _call(
            client, "DELETE", f"/analysis-setups/{setup_id}?delete_outcome=true"
        )

        assert response.status_code == 200
        assert response.get_json()["deleted"]["outcome"] is False
        assert _row("LabelCategory", outcome_id) is not None
        assert _row("Model", model_id) is not None

    def test_setup_without_outcome_reports_false(self, client, db_session):
        extraction_id = _make_extraction()
        setup_id = _make_setup(extraction_id, None, kind="unassigned")

        response = _call(
            client, "DELETE", f"/analysis-setups/{setup_id}?delete_outcome=true"
        )

        assert response.status_code == 200
        assert response.get_json()["deleted"]["outcome"] is False

    def test_other_users_setup_is_404_and_outcome_kept(self, client, db_session):
        extraction_id = _make_extraction()
        outcome_id = _make_outcome()
        setup_id = _make_setup(extraction_id, outcome_id)

        response = _call(
            client,
            "DELETE",
            f"/analysis-setups/{setup_id}?delete_outcome=true",
            user=OTHER_USER,
        )

        assert response.status_code == 404
        assert _row("LabelCategory", outcome_id) is not None
        assert _row("AnalysisSetup", setup_id) is not None
