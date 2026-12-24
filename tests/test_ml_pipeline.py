"""
Tests for the ML modeling pipeline.

Covers modeling utilities (normalization, dataset splitting, confidence intervals),
Classification and Survival pipeline construction, parameter grid generation,
label encoding, and cross-validation setup.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Modeling utilities (webapp/modeling/utils.py)
# ---------------------------------------------------------------------------


class TestNormalizationMethods:
    def test_select_standardizer(self):
        from modeling.utils import select_normalizer
        from sklearn.preprocessing import StandardScaler

        scaler = select_normalizer("standardization")
        assert isinstance(scaler, StandardScaler)

    def test_select_minmax(self):
        from modeling.utils import select_normalizer
        from sklearn.preprocessing import MinMaxScaler

        scaler = select_normalizer("minmax")
        assert isinstance(scaler, MinMaxScaler)

    def test_select_none(self):
        from modeling.utils import select_normalizer

        scaler = select_normalizer("unknown")
        assert scaler is None

    def test_generate_normalization_methods(self):
        from modeling.utils import generate_normalization_methods
        from sklearn.preprocessing import StandardScaler, MinMaxScaler

        methods = generate_normalization_methods()
        assert len(methods) == 2
        types = [type(m) for m in methods]
        assert StandardScaler in types
        assert MinMaxScaler in types


class TestDatasetSplitting:
    def test_preprocess_features_train_test(self):
        from modeling.utils import preprocess_features

        df = pd.DataFrame(
            {
                "PatientID": ["A", "B", "C", "D"],
                "feat1": [1, 2, 3, 4],
                "feat2": [5, 6, 7, 8],
            },
            index=["A", "B", "C", "D"],
        )
        result = preprocess_features(df, ["A", "B"], ["C"])
        assert "PatientID" not in result.columns
        assert len(result) == 3
        assert set(result.index) == {"A", "B", "C"}

    def test_preprocess_features_train_only(self):
        from modeling.utils import preprocess_features

        df = pd.DataFrame(
            {"PatientID": ["A", "B", "C"], "feat1": [1, 2, 3]},
            index=["A", "B", "C"],
        )
        result = preprocess_features(df, ["A", "B", "C"], None)
        assert len(result) == 3
        assert "PatientID" not in result.columns

    def test_preprocess_labels_train_test(self):
        from modeling.utils import preprocess_labels

        df = pd.DataFrame(
            {"Outcome": ["Pos", "Neg", "Pos", "Neg"]},
            index=["A", "B", "C", "D"],
        )
        result = preprocess_labels(df, ["A", "B"], ["C", "D"])
        assert len(result) == 4
        # Should be sorted by index
        assert list(result.index) == sorted(result.index)

    def test_split_dataset(self):
        from modeling.utils import split_dataset

        X = pd.DataFrame({"f1": [1, 2, 3, 4]}, index=["A", "B", "C", "D"])
        y = pd.DataFrame({"Outcome": [0, 1, 0, 1]}, index=["A", "B", "C", "D"])
        X_train, X_test, y_train, y_test = split_dataset(X, y, ["A", "B"], ["C", "D"])

        assert len(X_train) == 2
        assert len(X_test) == 2
        assert set(X_train.index) == {"A", "B"}
        assert set(X_test.index) == {"C", "D"}


class TestRandomSeed:
    def test_get_random_seed(self):
        from modeling.utils import get_random_seed

        assert get_random_seed() == 42


class TestStatisticalUtils:
    def test_corrected_std(self):
        from modeling.utils import corrected_std

        diffs = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
        std = corrected_std(diffs, n_train=80, n_test=20)
        assert std > 0
        assert np.isfinite(std)

    def test_compute_corrected_ttest(self):
        from modeling.utils import compute_corrected_ttest

        diffs = np.array([0.05, 0.1, 0.08, 0.12, 0.07])
        t_stat, p_val = compute_corrected_ttest(diffs, df=4, n_train=80, n_test=20)
        assert np.isfinite(t_stat)
        assert 0 <= p_val <= 1

    def test_corrected_ci(self):
        from modeling.utils import corrected_ci

        scores = np.array([0.75, 0.80, 0.78, 0.82, 0.77])
        ci = corrected_ci(scores, n_train=80, n_test=20, alpha=0.95)
        assert len(ci) == 2
        assert ci[0] < ci[1]  # lower < upper

    def test_compare_score(self):
        from modeling.utils import compare_score

        s1 = np.array([0.85, 0.82, 0.88, 0.84, 0.86])
        s2 = np.array([0.75, 0.78, 0.72, 0.77, 0.74])
        result = compare_score(s1, s2, n_train=80, n_test=20)

        assert "t_stat" in result
        assert "p_value" in result
        assert "proba M1 > M2" in result
        assert "proba M1 == M2" in result
        assert "proba M1 < M2" in result


# ---------------------------------------------------------------------------
# Classification pipeline
# ---------------------------------------------------------------------------


class TestClassificationPipeline:
    def test_get_pipeline(self):
        """Classification pipeline should have preprocessor + classifier steps."""
        from modeling.classification import Classification
        from sklearn.pipeline import Pipeline

        # We need to test the method without full init. Use a minimal mock.
        clf = Classification.__new__(Classification)
        clf.random_seed = 42
        clf.label_category = MagicMock()
        clf.label_category.pos_label = None
        clf.classes = None

        pipeline = clf.get_pipeline()
        assert isinstance(pipeline, Pipeline)
        step_names = [name for name, _ in pipeline.steps]
        assert "preprocessor" in step_names
        assert "classifier" in step_names

    def test_get_scoring_keys(self):
        """Scoring dict must include the expected metric keys."""
        clf = _make_classification_stub()
        scoring = clf.get_scoring()
        expected_keys = {"auc", "accuracy", "precision", "sensitivity", "specificity"}
        assert expected_keys == set(scoring.keys())

    def test_get_cv(self):
        from sklearn.model_selection import RepeatedStratifiedKFold

        clf = _make_classification_stub()
        cv = clf.get_cv(n_splits=5, n_repeats=1)
        assert isinstance(cv, RepeatedStratifiedKFold)

    def test_get_parameter_grid_structure(self):
        """Parameter grid should be a list of dicts with preprocessor + classifier."""
        clf = _make_classification_stub()
        clf.preprocessor = {"preprocessor": [None]}
        grid = clf.get_parameter_grid()
        assert isinstance(grid, list)
        assert len(grid) > 0
        for entry in grid:
            assert "preprocessor" in entry
            assert "classifier" in entry or any(
                k.startswith("classifier") for k in entry
            )

    def test_select_classifier_logistic_regression(self):
        clf = _make_classification_stub()
        options = clf.select_classifier("logistic_regression_lbfgs")
        assert "classifier" in options
        assert len(options["classifier"]) == 1

    def test_select_classifier_svm(self):
        clf = _make_classification_stub()
        options = clf.select_classifier("svm")
        assert "classifier" in options

    def test_select_classifier_random_forest(self):
        clf = _make_classification_stub()
        options = clf.select_classifier("random_forest")
        assert "classifier" in options

    def test_encode_labels_binary(self):
        """encode_labels should produce 0/1 encoded values."""
        clf = _make_classification_stub()
        clf.classes = ["Negative", "Positive"]
        clf.label_category = MagicMock()
        clf.label_category.pos_label = "Positive"

        labels = pd.DataFrame({"Outcome": ["Positive", "Negative", "Positive"]})
        encoded = clf.encode_labels(labels)
        assert set(encoded) <= {0, 1}

    def test_encode_labels_no_classes(self):
        """When classes is None, encode_labels should convert to int."""
        clf = _make_classification_stub()
        clf.classes = None

        labels = pd.DataFrame({"Outcome": [1, 0, 1, 0]})
        encoded = clf.encode_labels(labels)
        assert all(isinstance(v, int) for v in encoded)


class TestClassificationMethods:
    def test_classification_methods_list(self):
        from modeling.classification import CLASSIFICATION_METHODS

        assert "logistic_regression_lbfgs" in CLASSIFICATION_METHODS
        assert "logistic_regression_saga" in CLASSIFICATION_METHODS
        assert "svm" in CLASSIFICATION_METHODS
        assert "random_forest" in CLASSIFICATION_METHODS

    def test_classification_params_keys(self):
        from modeling.classification import (
            CLASSIFICATION_PARAMS,
            CLASSIFICATION_METHODS,
        )

        for method in CLASSIFICATION_METHODS:
            assert method in CLASSIFICATION_PARAMS


# ---------------------------------------------------------------------------
# Survival pipeline
# ---------------------------------------------------------------------------


class TestSurvivalPipeline:
    def test_get_pipeline(self):
        """Survival pipeline should have preprocessor + analyzer steps."""
        from modeling.survival import Survival
        from sklearn.pipeline import Pipeline

        surv = Survival.__new__(Survival)
        surv.random_seed = 42

        pipeline = surv.get_pipeline()
        assert isinstance(pipeline, Pipeline)
        step_names = [name for name, _ in pipeline.steps]
        assert "preprocessor" in step_names
        assert "analyzer" in step_names

    def test_get_scoring(self):
        surv = _make_survival_stub()
        scoring = surv.get_scoring()
        assert "c-index" in scoring

    def test_get_cv(self):
        from quantimage2_backend_common.modeling_utils import (
            SurvivalRepeatedStratifiedKFold,
        )

        surv = _make_survival_stub()
        cv = surv.get_cv(n_splits=3, n_repeats=1)
        assert isinstance(cv, SurvivalRepeatedStratifiedKFold)

    @pytest.mark.parametrize(
        "name, class_name, params",
        [
            (
                "coxph",
                "CoxPHSurvivalAnalysis",
                {"analyzer__alpha": [0.1], "analyzer__n_iter": [100]},
            ),
            ("coxnet", "CoxnetSurvivalAnalysis", {}),
            ("ipc_ridge", "IPCRidge", {}),
        ],
    )
    def test_method_key_selects_matching_analyzer(self, name, class_name, params):
        options = _make_survival_stub().select_survival_analyzer(name)

        assert [type(a).__name__ for a in options["analyzer"]] == [class_name]
        assert params.items() <= options.items()

    def test_encode_labels(self):
        """Survival encode_labels should produce a structured numpy array."""
        surv = _make_survival_stub()
        labels = pd.DataFrame({"Event": [1, 0, 1], "Time": [10.0, 20.0, 30.0]})
        encoded = surv.encode_labels(labels)
        assert hasattr(encoded, "dtype")
        assert "Event" in encoded.dtype.names
        assert "Time" in encoded.dtype.names


class TestSurvivalMethods:
    def test_survival_methods_and_params(self):
        from modeling.survival import SURVIVAL_METHODS, SURVIVAL_PARAMS

        assert SURVIVAL_METHODS == ["coxph", "coxnet", "ipc_ridge"]
        assert SURVIVAL_PARAMS == {
            "coxph": {"alpha": [0.1], "n_iter": [100]},
            "coxnet": {"n_alphas": [100], "l1_ratio": [0.5]},
            "ipc_ridge": {"alpha": [1]},
        }


class TestCoxPHFeatureLimit:
    """CoxPH is only a grid-search candidate up to COXPH_MAX_FEATURES features."""

    def test_large_training_does_not_disable_coxph_for_later_ones(self):
        large = _make_survival_stub(n_features=501)
        small = _make_survival_stub(n_features=500)

        assert large.get_survival_methods() == ["coxnet", "ipc_ridge"]
        assert small.get_survival_methods() == ["coxph", "coxnet", "ipc_ridge"]

    def test_grid_keeps_coxph_at_the_limit(self):
        # The input frame has 501 columns: 500 features + PatientID
        grid = _build_survival(n_features=500).get_parameter_grid()

        assert _analyzer_names(grid) == [
            "CoxPHSurvivalAnalysis",
            "CoxnetSurvivalAnalysis",
            "IPCRidge",
        ]
        assert grid[0]["analyzer__alpha"] == [0.1]
        assert grid[0]["analyzer__n_iter"] == [100]
        assert all(len(entry["preprocessor"]) == 2 for entry in grid)

    def test_grid_drops_coxph_and_its_params_above_the_limit(self):
        grid = _build_survival(n_features=501).get_parameter_grid()

        assert _analyzer_names(grid) == ["CoxnetSurvivalAnalysis", "IPCRidge"]
        assert all(len(entry["preprocessor"]) == 2 for entry in grid)
        for entry in grid:
            assert not {"analyzer__alpha", "analyzer__n_iter"} & set(entry)

    def test_building_the_grid_warns_only_when_coxph_is_skipped(self, caplog):
        caplog.set_level(logging.DEBUG, logger="modeling.survival")

        _build_survival(n_features=500).get_parameter_grid()
        assert _survival_logs(caplog) == []

        _build_survival(n_features=501).get_parameter_grid()
        (record,) = _survival_logs(caplog)
        assert record.levelno == logging.WARNING
        assert "501" in record.getMessage()
        assert "500" in record.getMessage()

    @pytest.mark.parametrize(
        "n_features, n_methods, expected_steps, n_warnings",
        [(500, 3, 30, 0), (501, 2, 20, 1)],
    )
    def test_create_model_step_count_matches_the_grid_sent_to_the_worker(
        self,
        mock_celery,
        auth_context,
        caplog,
        n_features,
        n_methods,
        expected_steps,
        n_warnings,
    ):
        from sklearn.model_selection import ParameterGrid

        caplog.set_level(logging.DEBUG, logger="modeling.survival")

        n_steps = _build_survival(n_features).create_model()

        mock_celery.send_task.assert_called_once()
        call = mock_celery.send_task.call_args
        assert call.args == ("quantimage2tasks.train",)
        sent = call.kwargs["kwargs"]
        assert len(sent["parameter_grid"]) == n_methods
        assert sent["cv"].get_n_splits() == 5
        assert n_steps == len(ParameterGrid(sent["parameter_grid"])) * 5
        assert n_steps == expected_steps
        assert len(_survival_logs(caplog)) == n_warnings

    def test_classification_candidates_do_not_depend_on_feature_count(
        self, mock_celery, auth_context
    ):
        steps = [_build_classification(n).create_model() for n in (2, 501)]

        small, large = [
            [type(entry["classifier"][0]).__name__ for entry in grid]
            for grid in (
                call.kwargs["kwargs"]["parameter_grid"]
                for call in mock_celery.send_task.call_args_list
            )
        ]
        assert (
            large
            == small
            == [
                "LogisticRegression",
                "LogisticRegression",
                "CalibratedClassifierCV",
                "RandomForestClassifier",
            ]
        )
        assert steps[0] == steps[1]


# ---------------------------------------------------------------------------
# Modeling utilities (shared/modeling_utils.py)
# ---------------------------------------------------------------------------


class TestCIndexScore:
    def test_c_index_score(self):
        from quantimage2_backend_common.modeling_utils import c_index_score
        from sksurv.util import Surv

        y_true = Surv.from_arrays([True, False, True, False], [10, 20, 30, 40])
        y_pred = np.array([3.0, 1.0, 4.0, 2.0])

        score = c_index_score(y_true, y_pred)
        assert 0 <= score <= 1


class TestSurvivalRepeatedStratifiedKFold:
    def test_split_uses_event_for_stratification(self):
        from quantimage2_backend_common.modeling_utils import (
            SurvivalRepeatedStratifiedKFold,
        )
        from sksurv.util import Surv

        X = np.random.rand(20, 3)
        y = Surv.from_arrays(
            [True, False] * 10,
            [float(i) for i in range(20)],
        )

        cv = SurvivalRepeatedStratifiedKFold(n_splits=2, n_repeats=1, random_state=42)
        splits = list(cv.split(X, y))
        assert len(splits) == 2

        for train_idx, test_idx in splits:
            assert len(train_idx) > 0
            assert len(test_idx) > 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_classification_stub():
    """Create a Classification instance without full __init__."""
    from modeling.classification import Classification

    clf = Classification.__new__(Classification)
    clf.random_seed = 42
    clf.label_category = MagicMock()
    clf.label_category.pos_label = None
    clf.classes = None
    clf.preprocessor = {"preprocessor": [None]}
    return clf


def _make_survival_stub(n_features=3):
    """Create a Survival instance without full __init__."""
    from modeling.survival import Survival

    surv = Survival.__new__(Survival)
    surv.random_seed = 42
    surv.preprocessor = {"preprocessor": [None]}
    surv.feature_names = [f"f{i}" for i in range(n_features)]
    return surv


def _build_model(model_class, label_type, estimator_step, labels, n_features):
    """Construct a model as service.machine_learning.train_model does.

    The features frame holds ``n_features`` feature columns plus PatientID.
    """
    patients = list(labels.index)
    features = pd.DataFrame(
        np.random.default_rng(0).random((len(patients), n_features)),
        index=patients,
        columns=[f"f{i}" for i in range(n_features)],
    )
    features.insert(0, "PatientID", patients)

    return model_class(
        feature_extraction_id=1,
        collection_id=None,
        album={"album_id": "test-album-id", "name": "Test Album"},
        feature_selection=None,
        feature_names=features.columns,
        estimator_step=estimator_step,
        label_category=SimpleNamespace(label_type=label_type, pos_label=None),
        features_df=features,
        labels_df=labels,
        data_splitting_type="fulldataset",
        train_test_splitting_type=None,
        training_patients=patients,
        test_patients=None,
        random_seed=42,
        refit_metric=None,
        training_id=1,
    )


def _build_survival(n_features):
    from modeling.survival import Survival

    # 6 patients per event value, enough for the default 5 folds
    labels = pd.DataFrame(
        {"Time": np.arange(1.0, 13.0), "Event": [0, 1] * 6},
        index=[f"P{i:02d}" for i in range(12)],
    )
    return _build_model(Survival, "Survival", "analyzer", labels, n_features)


def _build_classification(n_features):
    from modeling.classification import Classification

    labels = pd.DataFrame(
        {"Outcome": [0, 1] * 6}, index=[f"P{i:02d}" for i in range(12)]
    )
    return _build_model(
        Classification, "Classification", "classifier", labels, n_features
    )


def _analyzer_names(grid):
    return [type(a).__name__ for entry in grid for a in entry["analyzer"]]


def _survival_logs(caplog):
    return [r for r in caplog.records if r.name == "modeling.survival"]
