import numpy as np

from quantimage2_backend_common.models import (
    Modality,
    ROI,
    FeatureDefinition,
    FeatureValue,
    FeatureExtraction,
)

OKAPY_PATIENT_ID_FIELD = "patient"
OKAPY_MODALITY_FIELD = "modality"
# Okapy's modality including the submodality parsed from SeriesDescription
# (e.g. "MR_T2MAP"); "modality" itself is always the bare DICOM modality.
OKAPY_MODALITY_KEY_FIELD = "modality_key"
OKAPY_ROI_FIELD = "VOI"
OKAPY_FEATURE_NAME_FIELD = "feature_name"
OKAPY_FEATURE_VALUE_FIELD = "feature_value"


def to_real_value(value):
    """Drop round-off imaginary parts from a feature value.

    PyRadiomics computes shape features with numpy.linalg.eigvals, which can
    return complex eigenvalues with ~1e-17 imaginary parts depending on the
    CPU-specific OpenBLAS kernel. MySQL rejects complex values for the FLOAT
    column, failing the whole study. Genuinely complex values are stored as NULL.
    """
    if isinstance(value, complex) or np.iscomplexobj(value):
        real = np.real_if_close(value, tol=1000)
        return float(real) if np.isrealobj(real) else None
    return value


def stored_modalities(features):
    """Return the modality name to store for each feature row.

    Uses okapy's ``modality_key`` (e.g. ``MR_T2MAP`` when submodalities are
    enabled), so each MR submodality gets its own modality. Storing the bare
    ``modality`` would merge every MR series of a patient into one ``MR``
    modality whose feature values overwrite each other. Falls back to
    ``modality`` when the column is missing or empty.
    """
    modality = features[OKAPY_MODALITY_FIELD]
    if OKAPY_MODALITY_KEY_FIELD not in features.columns:
        return modality
    return features[OKAPY_MODALITY_KEY_FIELD].fillna(modality)


def store_features(feature_extraction_task_id, feature_extraction_id, features):

    feature_extraction = FeatureExtraction.find_by_id(feature_extraction_id)

    # If extraction was deleted (cancelled), skip storing features
    if not feature_extraction:
        print(
            f"Feature extraction {feature_extraction_id} not found (likely cancelled), skipping storage"
        )
        return

    # Store or retrieve metadata (modalities, ROIs & feature definitions) first
    row_modalities = stored_modalities(features)
    modalities = list(row_modalities.unique())
    modality_instances = store_extraction_associations(
        Modality, modalities, feature_extraction.modalities
    )
    feature_extraction.modalities = modality_instances

    rois = list(features[OKAPY_ROI_FIELD].unique())
    roi_instances = store_extraction_associations(ROI, rois, feature_extraction.rois)
    feature_extraction.rois = roi_instances

    feature_names = list(features[OKAPY_FEATURE_NAME_FIELD].unique())
    feature_definition_instances = store_extraction_associations(
        FeatureDefinition, feature_names, feature_extraction.feature_definitions
    )
    feature_extraction.feature_definitions = feature_definition_instances
    feature_extraction.save_to_db()

    modalities_map = {modality.name: modality.id for modality in modality_instances}
    rois_map = {roi.name: roi.id for roi in roi_instances}
    definitions_map = {
        definition.name: definition.id for definition in feature_definition_instances
    }

    # Store feature values
    feature_value_instances = []

    # Build instances to save in bulk
    for (_, row), modality in zip(features.iterrows(), row_modalities):
        feature_value_instance = {
            "value": to_real_value(row[OKAPY_FEATURE_VALUE_FIELD]),
            "feature_definition_id": definitions_map[row[OKAPY_FEATURE_NAME_FIELD]],
            "feature_extraction_task_id": feature_extraction_task_id,
            "modality_id": modalities_map[modality],
            "roi_id": rois_map[row[OKAPY_ROI_FIELD]],
        }

        feature_value_instances.append(feature_value_instance)

    # Batch create the instances
    FeatureValue.save_features_batch(feature_value_instances)
    return feature_value_instances


def store_modalities(modalities):
    modality_instances = []

    for modality in modalities:
        instance, created = Modality.get_or_create(
            criteria={
                "name": modality,
            },
            defaults={"name": modality},
        )
        modality_instances.append(instance)

    return modality_instances


def store_extraction_associations(model, names, existing):
    instances = []

    existing_map = {x.name: x for x in existing}

    for name in names:
        if name not in existing_map:
            instance, created = model.get_or_create(
                criteria={"name": name},
                defaults={"name": name},
            )
        else:
            instance = existing_map[name]

        instances.append(instance)

    return instances
