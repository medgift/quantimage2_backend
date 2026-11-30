"""
Worker side of analysis setups (issue #61): the ``quantimage2tasks.train`` task
accepts ``setup_id`` and stores it on the ``Model`` row it creates.

Only runs where the worker dependencies (okapy) are installed, i.e. in the
celery_training image. Heavy work and I/O are mocked by the ``train_env``
fixture shared with ``test_survival_test_set_errors``.
"""

import inspect

from tests.test_survival_test_set_errors import (  # noqa: F401  (fixture import)
    _final_body,
    _survival_kwargs,
    requires_okapy,
    train_env,
)


def _model_arguments(model_mock):
    """Arguments the task passed to Model(...), bound to the real signature."""
    from quantimage2_backend_common.models import Model

    call = model_mock.call_args
    bound = inspect.signature(Model.__init__).bind(None, *call.args, **call.kwargs)
    return bound.arguments


@requires_okapy
class TestTrainTaskStoresSetup:
    def test_setup_id_is_stored_on_the_created_model(self, train_env):
        train_env["tasks"].train_model.run(
            **_survival_kwargs(n_test=13, test_events=1), setup_id=77
        )

        assert _final_body(train_env).get("complete") is True
        train_env["Model"].assert_called_once()
        arguments = _model_arguments(train_env["Model"])
        assert arguments["setup_id"] == 77
        assert arguments["label_category_id"] == 9
        assert arguments["feature_extraction_id"] == 1
        train_env["Model"].return_value.save_to_db.assert_called_once()

    def test_task_signature_accepts_setup_id(self, train_env):
        params = inspect.signature(train_env["tasks"].train_model.run).parameters
        assert "setup_id" in params
