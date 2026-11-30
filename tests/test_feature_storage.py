"""
Tests for feature storage functions.

Covers store_features(), store_extraction_associations(), and feature
retrieval via FeatureValue model methods.
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# store_features
# ---------------------------------------------------------------------------


class TestStoreFeatures:
    def _create_extraction(self, db_session):
        """Create a FeatureExtraction + Task for testing."""
        from quantimage2_backend_common.models import (
            FeatureExtraction,
            FeatureExtractionTask,
        )

        extraction = FeatureExtraction("user-store", "album-store")
        extraction.save_to_db()

        task = FeatureExtractionTask(extraction.id, "study-store-1", "celery-123")
        task.save_to_db()

        return extraction, task

    def test_store_features_basic(self, app, db_session):
        from quantimage2_backend_common.feature_storage import store_features
        from quantimage2_backend_common.models import FeatureValue

        extraction, task = self._create_extraction(db_session)

        features_df = pd.DataFrame(
            {
                "patient": ["P1", "P1", "P2", "P2"],
                "modality": ["CT", "CT", "CT", "CT"],
                "VOI": ["GTV", "GTV", "GTV", "GTV"],
                "feature_name": ["feat_a", "feat_b", "feat_a", "feat_b"],
                "feature_value": [1.0, 2.0, 3.0, 4.0],
            }
        )

        result = store_features(task.id, extraction.id, features_df)
        assert len(result) == 4

    def test_store_features_creates_modality(self, app, db_session):
        from quantimage2_backend_common.feature_storage import store_features
        from quantimage2_backend_common.models import Modality

        extraction, task = self._create_extraction(db_session)

        features_df = pd.DataFrame(
            {
                "patient": ["P1"],
                "modality": ["MR_STORE_TEST"],
                "VOI": ["GTV_STORE"],
                "feature_name": ["original_test_feature"],
                "feature_value": [42.0],
            }
        )

        store_features(task.id, extraction.id, features_df)

        modality, created = Modality.get_or_create(
            criteria={"name": "MR_STORE_TEST"},
            defaults={"name": "MR_STORE_TEST"},
        )
        assert created is False  # Already exists

    def test_store_features_creates_roi(self, app, db_session):
        from quantimage2_backend_common.feature_storage import store_features
        from quantimage2_backend_common.models import ROI

        extraction, task = self._create_extraction(db_session)

        features_df = pd.DataFrame(
            {
                "patient": ["P1"],
                "modality": ["CT"],
                "VOI": ["GTV-NEW"],
                "feature_name": ["original_test"],
                "feature_value": [1.0],
            }
        )

        store_features(task.id, extraction.id, features_df)

        roi, created = ROI.get_or_create(
            criteria={"name": "GTV-NEW"},
            defaults={"name": "GTV-NEW"},
        )
        assert created is False

    def test_store_features_creates_feature_definitions(self, app, db_session):
        from quantimage2_backend_common.feature_storage import store_features
        from quantimage2_backend_common.models import FeatureDefinition

        extraction, task = self._create_extraction(db_session)

        features_df = pd.DataFrame(
            {
                "patient": ["P1", "P1"],
                "modality": ["CT", "CT"],
                "VOI": ["GTV", "GTV"],
                "feature_name": ["unique_feat_alpha", "unique_feat_beta"],
                "feature_value": [1.0, 2.0],
            }
        )

        store_features(task.id, extraction.id, features_df)

        found = FeatureDefinition.find_by_name(
            ["unique_feat_alpha", "unique_feat_beta"]
        )
        names = {f.name for f in found}
        assert "unique_feat_alpha" in names
        assert "unique_feat_beta" in names

    def test_store_features_cancelled_extraction(self, app, db_session):
        """If extraction was deleted, store_features should return None."""
        from quantimage2_backend_common.feature_storage import store_features

        # Non-existent extraction ID — positional args match function signature
        result = store_features(1, 99999, pd.DataFrame())
        assert result is None

    def test_store_features_associates_modalities_with_extraction(
        self, app, db_session
    ):
        from quantimage2_backend_common.feature_storage import store_features
        from quantimage2_backend_common.models import FeatureExtraction

        extraction, task = self._create_extraction(db_session)

        features_df = pd.DataFrame(
            {
                "patient": ["P1", "P1"],
                "modality": ["CT_ASSOC", "PT_ASSOC"],
                "VOI": ["GTV", "GTV"],
                "feature_name": ["original_f1", "original_f1"],
                "feature_value": [1.0, 2.0],
            }
        )

        store_features(task.id, extraction.id, features_df)

        # Reload extraction
        found = FeatureExtraction.find_by_id(extraction.id)
        modality_names = {m.name for m in found.modalities}
        assert "CT_ASSOC" in modality_names
        assert "PT_ASSOC" in modality_names

    def test_store_features_complex_values_stored_as_real(self, app, db_session):
        """Round-off complex values (PyRadiomics eigvals on some CPUs) are stored
        as plain floats instead of failing the insert."""
        from quantimage2_backend_common.feature_storage import store_features
        from quantimage2_backend_common.models import FeatureValue

        extraction, task = self._create_extraction(db_session)

        # One complex value upcasts the whole column, as seen in production
        features_df = pd.DataFrame(
            {
                "patient": ["P1", "P1", "P1"],
                "modality": ["PT", "PT", "PT"],
                "VOI": ["GTV", "GTV", "GTV"],
                "feature_name": [
                    "original_shape_Elongation",
                    "original_shape_Maximum3DDiameter",
                    "original_firstorder_SUVpeak",
                ],
                "feature_value": [
                    0.9999999999999999 - 4.298538814446003e-17j,
                    43.80140952712024 + 0j,
                    2.4599379991230212,
                ],
            }
        )
        assert features_df["feature_value"].dtype.kind == "c"

        store_features(task.id, extraction.id, features_df)

        values = sorted(
            fv.value
            for fv in FeatureValue.query.filter_by(
                feature_extraction_task_id=task.id
            ).all()
        )
        assert values == pytest.approx(
            [0.9999999999999999, 2.4599379991230212, 43.80140952712024]
        )
        assert all(isinstance(v, float) for v in values)

    def _stored_by_modality(self, task_id):
        from quantimage2_backend_common.models import FeatureValue, Modality

        names = {m.id: m.name for m in Modality.query.all()}
        return {
            names[fv.modality_id]: fv.value
            for fv in FeatureValue.query.filter_by(
                feature_extraction_task_id=task_id
            ).all()
        }

    def test_store_features_keeps_submodalities(self, app, db_session):
        """Okapy's bare ``modality`` is "MR" for every MR series; the submodality
        lives in ``modality_key``. Each submodality must be its own modality,
        otherwise all MR series collapse into one "MR" (regression)."""
        from quantimage2_backend_common.feature_storage import store_features
        from quantimage2_backend_common.models import FeatureExtraction

        extraction, task = self._create_extraction(db_session)

        # Shape of okapy's long-format output; the duplicate index labels mimic
        # a DataFrame concatenated from several studies.
        features_df = pd.DataFrame(
            {
                "patient_id": ["P1", "P1", "P1"],
                "modality": ["CT", "MR", "MR"],
                "submodality": [None, "T2MAP", "ADC"],
                "modality_key": ["CT", "MR_T2MAP", "MR_ADC"],
                "VOI": ["GTV", "GTV", "GTV"],
                "feature_name": ["original_firstorder_Mean"] * 3,
                "feature_value": [1.0, 2.0, 3.0],
            },
            index=[0, 0, 1],
        )

        store_features(task.id, extraction.id, features_df)

        found = FeatureExtraction.find_by_id(extraction.id)
        assert {m.name for m in found.modalities} == {"CT", "MR_T2MAP", "MR_ADC"}
        assert self._stored_by_modality(task.id) == {
            "CT": 1.0,
            "MR_T2MAP": 2.0,
            "MR_ADC": 3.0,
        }

    def test_store_features_missing_modality_key_falls_back(self, app, db_session):
        """Rows without a ``modality_key`` value use the bare ``modality``."""
        from quantimage2_backend_common.feature_storage import store_features

        extraction, task = self._create_extraction(db_session)

        features_df = pd.DataFrame(
            {
                "patient_id": ["P1", "P1"],
                "modality": ["PT_FALLBACK", "MR"],
                "modality_key": [None, "MR_FALLBACK"],
                "VOI": ["GTV", "GTV"],
                "feature_name": ["original_firstorder_Mean"] * 2,
                "feature_value": [4.0, 5.0],
            }
        )

        store_features(task.id, extraction.id, features_df)

        assert self._stored_by_modality(task.id) == {
            "PT_FALLBACK": 4.0,
            "MR_FALLBACK": 5.0,
        }


# ---------------------------------------------------------------------------
# to_real_value
# ---------------------------------------------------------------------------


class TestToRealValue:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (0.9999999999999999 - 4.298538814446003e-17j, 0.9999999999999999),
            (
                np.complex128(36.3646715290083 + 7.815747602101081e-16j),
                36.3646715290083,
            ),
            (43.80140952712024 + 0j, 43.80140952712024),
        ],
    )
    def test_round_off_imaginary_part_dropped(self, value, expected):
        from quantimage2_backend_common.feature_storage import to_real_value

        result = to_real_value(value)
        assert type(result) is float
        assert result == expected

    def test_genuinely_complex_becomes_none(self):
        from quantimage2_backend_common.feature_storage import to_real_value

        assert to_real_value(1 + 1j) is None

    @pytest.mark.parametrize("value", [2.5, np.float64(2.5), 0, None])
    def test_real_values_unchanged(self, value):
        from quantimage2_backend_common.feature_storage import to_real_value

        assert to_real_value(value) is value


# ---------------------------------------------------------------------------
# store_extraction_associations
# ---------------------------------------------------------------------------


class TestStoreExtractionAssociations:
    def test_creates_new_associations(self, app, db_session):
        from quantimage2_backend_common.feature_storage import (
            store_extraction_associations,
        )
        from quantimage2_backend_common.models import Modality

        instances = store_extraction_associations(
            Modality, ["NewMod1", "NewMod2"], existing=[]
        )
        assert len(instances) == 2
        names = {i.name for i in instances}
        assert "NewMod1" in names
        assert "NewMod2" in names

    def test_reuses_existing_associations(self, app, db_session):
        from quantimage2_backend_common.feature_storage import (
            store_extraction_associations,
        )
        from quantimage2_backend_common.models import Modality

        existing_mod = Modality("ExistingMod")
        existing_mod.save_to_db()

        instances = store_extraction_associations(
            Modality, ["ExistingMod", "BrandNew"], existing=[existing_mod]
        )
        assert len(instances) == 2
        # The existing modality should be the same object
        existing_instance = next(i for i in instances if i.name == "ExistingMod")
        assert existing_instance.id == existing_mod.id

    def test_mixed_new_and_existing(self, app, db_session):
        from quantimage2_backend_common.feature_storage import (
            store_extraction_associations,
        )
        from quantimage2_backend_common.models import ROI

        roi1 = ROI("ROI_EXIST")
        roi1.save_to_db()

        instances = store_extraction_associations(
            ROI, ["ROI_EXIST", "ROI_NEW"], existing=[roi1]
        )
        assert len(instances) == 2
