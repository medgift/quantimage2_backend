"""
Audit of the training task (issue #61): when saving the Model row fails (e.g.
its analysis setup was deleted during training), the joblib file is removed and
the error reaches the task's failure handling. Runs only where okapy is
installed (celery_training image).
"""

from tests.test_survival_test_set_errors import (  # noqa: F401  (fixture import)
    _final_body,
    _survival_kwargs,
    requires_okapy,
    train_env,
)


@requires_okapy
class TestSaveFailureCleansUpModelFile:
    def test_model_file_removed_and_failure_reported(self, train_env):
        model_path = train_env["get_model_path"].return_value
        import os

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        # joblib is mocked: create the file the real dump would have written
        train_env["joblib"].dump.side_effect = lambda _obj, path, *a, **k: open(
            path, "wb"
        ).write(b"model")
        train_env["Model"].return_value.save_to_db.side_effect = RuntimeError(
            "setup deleted"
        )

        train_env["tasks"].train_model.run(
            **_survival_kwargs(n_test=13, test_events=1), setup_id=77
        )

        train_env["Model"].return_value.save_to_db.assert_called_once()
        assert not os.path.exists(model_path)
        train_env["db"].session.rollback.assert_called()
        body = _final_body(train_env)
        assert body.get("failed") is True
        assert "setup deleted" in body.get("error", "")
        assert not body.get("complete")
