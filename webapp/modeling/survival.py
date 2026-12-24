import logging

from sklearn.pipeline import Pipeline
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis, IPCRidge

from quantimage2_backend_common.modeling_utils import (
    CIndexScorer,
    SurvivalRepeatedStratifiedKFold,
)
from quantimage2_backend_common.utils import CV_SPLITS, CV_REPEATS
from modeling.modeling import Modeling

from sksurv.util import Surv

from service.feature_transformation import (
    OUTCOME_FIELD_SURVIVAL_EVENT,
    OUTCOME_FIELD_SURVIVAL_TIME,
)

logger = logging.getLogger(__name__)

SURVIVAL_METHODS = ["coxph", "coxnet", "ipc_ridge"]
SURVIVAL_PARAMS = {
    "coxph": {"alpha": [0.1], "n_iter": [100]},
    "coxnet": {"n_alphas": [100], "l1_ratio": [0.5]},
    "ipc_ridge": {"alpha": [1]},
}

# CoxPH is only a candidate up to this many features: its fit time grows faster
# than p^2 (hours per training with thousands of features).
# Keep in sync with COXPH_MAX_FEATURES in quantimage2-frontend/src/Train.js.
COXPH_MAX_FEATURES = 500


class Survival(Modeling):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def select_survival_analyzer(self, analyzer_name):
        if analyzer_name == "coxph":
            options = {"analyzer": [CoxPHSurvivalAnalysis()]}
            for key, value in SURVIVAL_PARAMS[analyzer_name].items():
                options[f"analyzer__{key}"] = value
            return options
        elif analyzer_name == "coxnet":
            return {"analyzer": [CoxnetSurvivalAnalysis()]}
        elif analyzer_name == "ipc_ridge":
            return {"analyzer": [IPCRidge()]}

    def encode_labels(self, labels):
        # Transform Event column to boolean
        labels_copy = labels.copy()
        labels_copy["Event"] = labels_copy["Event"].astype(bool)

        # Transform to structured array
        encoded_labels = Surv.from_dataframe(
            OUTCOME_FIELD_SURVIVAL_EVENT, OUTCOME_FIELD_SURVIVAL_TIME, labels_copy
        )

        return encoded_labels

    def get_cv(self, n_splits=CV_SPLITS, n_repeats=CV_REPEATS):
        return SurvivalRepeatedStratifiedKFold(
            random_state=self.random_seed, n_splits=n_splits, n_repeats=n_repeats
        )

    def get_scoring(self):
        # return {"c-index": as_concordance_index_ipcw_scorer}
        return {"c-index": CIndexScorer()}

    def get_pipeline(self):
        return Pipeline([("preprocessor", None), ("analyzer", None)])

    def get_survival_methods(self):
        """Methods to compare: CoxPH is left out above COXPH_MAX_FEATURES features."""
        n_features = len(self.feature_names)
        if n_features <= COXPH_MAX_FEATURES:
            return list(SURVIVAL_METHODS)

        # WARNING, not INFO: the webapp doesn't configure logging, so INFO is dropped
        logger.warning(
            "Skipping CoxPH candidate: %d features > limit of %d",
            n_features,
            COXPH_MAX_FEATURES,
        )
        return [method for method in SURVIVAL_METHODS if method != "coxph"]

    def get_parameter_grid(self):
        methods = []
        for survival_method in self.get_survival_methods():
            methods.append(
                {**self.preprocessor, **self.select_survival_analyzer(survival_method)}
            )

        return methods
