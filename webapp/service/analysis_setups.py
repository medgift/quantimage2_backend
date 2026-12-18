"""Analysis setups (issue #61): create / patch / lock / copy / delete logic.

A setup is an outcome (label category) plus a data split on one extraction,
frozen by an explicit lock. Every function here takes the requesting user's ID
and raises ``SetupError`` (status + message) for anything the route must turn
into an error response. Objects of another user are reported as 404, never
403, so a caller can't probe which IDs exist.

NOTE: never log patient IDs or label values.
"""

import logging
import os
from typing import Any, Dict, List

from flask import g

from quantimage2_backend_common.const import (
    DATA_SPLITTING_TYPES,
    FEATURE_ID_SEPARATOR,
    TRAIN_TEST_SPLIT_TYPES,
)
from quantimage2_backend_common.models import (
    ANALYSIS_SETUP_KINDS,
    AnalysisSetup,
    FeatureCollection,
    FeatureExtraction,
    Label,
    LabelCategory,
    Model,
    NAME_MAX_LENGTH,
    _utcnow,
    db,
    is_complete_label,
    outcome_columns,
)

logger = logging.getLogger(__name__)

EDITABLE_FIELDS = {
    "name",
    "label_category_id",
    "data_splitting_type",
    "train_test_split_type",
    "training_patients",
    "test_patients",
}
DATA_SPLITTING_VALUES = {t.value for t in DATA_SPLITTING_TYPES}
TRAIN_TEST_SPLIT_VALUES = {t.value for t in TRAIN_TEST_SPLIT_TYPES}


class SetupError(Exception):
    def __init__(self, status_code: int, message: str, details=None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.details = details

    def to_dict(self) -> Dict[str, Any]:
        body = {"error": self.message}
        if self.details is not None:
            body["details"] = self.details
        return body


# ---------------------------------------------------------------------------
# External boundary (Kheops / features cache) — mocked in tests
# ---------------------------------------------------------------------------


def _extraction_features_df(extraction):
    """The extraction's features DataFrame, read once per request (memoized
    on ``flask.g``): a copy with collections needs both patients and feature IDs."""
    # Imported here: routes.features pulls in the whole features blueprint
    from routes.features import get_features_cache_or_db

    cache = g.setdefault("_extraction_features_dfs", {})
    if extraction.id not in cache:
        _, cache[extraction.id] = get_features_cache_or_db(extraction, g.token)
    return cache[extraction.id]


def get_extraction_patients(extraction) -> List[str]:
    """Patient IDs present in the extraction's features."""
    features_df = _extraction_features_df(extraction)
    return list(dict.fromkeys(features_df["PatientID"].astype(str)))


def get_extraction_feature_ids(extraction) -> List[str]:
    """Radiomics feature IDs (``{modality}‑{roi}‑{feature}``) of the extraction."""
    from service.machine_learning import concatenate_modalities_rois

    features_df = _extraction_features_df(extraction)
    concatenated = concatenate_modalities_rois(features_df)
    return [column for column in concatenated.columns if column != "PatientID"]


# ---------------------------------------------------------------------------
# Lookups (404 for anything not owned)
# ---------------------------------------------------------------------------


def get_owned_setup(setup_id, user_id) -> AnalysisSetup:
    setup = AnalysisSetup.find_owned(setup_id, user_id)
    if setup is None:
        raise SetupError(404, f"Analysis setup {setup_id} not found")
    return setup


def get_owned_extraction(extraction_id, user_id) -> FeatureExtraction:
    extraction = FeatureExtraction.find_owned(extraction_id, user_id)
    if extraction is None:
        raise SetupError(404, f"Feature extraction {extraction_id} not found")
    return extraction


def _get_outcome_for_extraction(label_category_id, extraction, user_id):
    """The outcome must belong to the user and to the extraction's album."""
    category = (
        LabelCategory.find_by_id(label_category_id)
        if label_category_id is not None
        else None
    )
    if (
        category is None
        or category.user_id != user_id
        or category.album_id != extraction.album_id
    ):
        raise SetupError(404, f"Outcome {label_category_id} not found")
    return category


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


COPY_SUFFIX = " (copy)"


def copy_name(name: str) -> str:
    """``"<name> (copy)"``, truncated to fit the name columns."""
    return name[: NAME_MAX_LENGTH - len(COPY_SUFFIX)] + COPY_SUFFIX


def _validate_name(name) -> str:
    if not isinstance(name, str) or not name.strip():
        raise SetupError(400, "A non-empty name is required")
    if len(name.strip()) > NAME_MAX_LENGTH:
        raise SetupError(400, f"The name must be at most {NAME_MAX_LENGTH} characters")
    return name.strip()


def _validate_patient_list(value, key):
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise SetupError(400, f"{key} must be a list of patient IDs")
    return value


def _complete_label_patients(label_category) -> set:
    return {
        label.patient_id
        for label in Label.find_by_label_category(label_category.id)
        if is_complete_label(label.label_content, label_category.label_type)
    }


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def _to_dicts(setups) -> List[dict]:
    counts = AnalysisSetup.count_children([s.id for s in setups])
    return [s.to_dict(counts=counts) for s in setups]


def list_by_extraction(extraction_id, user_id) -> List[dict]:
    get_owned_extraction(extraction_id, user_id)
    return _to_dicts(AnalysisSetup.find_by_extraction(extraction_id, user_id))


def list_by_album(album_id, user_id) -> List[dict]:
    return _to_dicts(AnalysisSetup.find_by_album(album_id, user_id))


def create_setup(extraction_id, body, user_id) -> AnalysisSetup:
    extraction = get_owned_extraction(extraction_id, user_id)
    if not isinstance(body, dict):
        raise SetupError(400, "A JSON body is required")
    name = _validate_name(body.get("name"))
    if "label_category_id" not in body:
        raise SetupError(400, "label_category_id is required")
    category = _get_outcome_for_extraction(
        body["label_category_id"], extraction, user_id
    )

    setup = AnalysisSetup(
        user_id=user_id,
        feature_extraction_id=extraction.id,
        label_category_id=category.id,
        name=name,
        kind=ANALYSIS_SETUP_KINDS.STANDARD.value,
        mixed_splits=False,
        data_splitting_type=DATA_SPLITTING_TYPES.TRAINTESTSPLIT.value,
        train_test_split_type=TRAIN_TEST_SPLIT_TYPES.AUTO.value,
        training_patients=[],
        test_patients=[],
    )
    setup.save_to_db()
    return setup


def patch_setup(setup_id, body, user_id) -> AnalysisSetup:
    setup = get_owned_setup(setup_id, user_id)
    if not isinstance(body, dict) or not body:
        raise SetupError(400, "A non-empty JSON object is required")

    unknown = sorted(set(body) - EDITABLE_FIELDS)
    if unknown:
        raise SetupError(400, f"Unknown or read-only fields: {', '.join(unknown)}")

    # Validate every value before touching the row
    changes = {}
    if "name" in body:
        changes["name"] = _validate_name(body["name"])
    if "data_splitting_type" in body:
        if body["data_splitting_type"] not in DATA_SPLITTING_VALUES:
            raise SetupError(400, "Invalid data_splitting_type")
        changes["data_splitting_type"] = body["data_splitting_type"]
    if "train_test_split_type" in body:
        if body["train_test_split_type"] not in TRAIN_TEST_SPLIT_VALUES:
            raise SetupError(400, "Invalid train_test_split_type")
        changes["train_test_split_type"] = body["train_test_split_type"]
    for key in ("training_patients", "test_patients"):
        if key in body:
            changes[key] = _validate_patient_list(body[key], key)
    # Clearing the split means a new random split: it can't stay "manual"
    split_cleared = all(
        key in changes and changes[key] is None
        for key in ("training_patients", "test_patients")
    )
    if split_cleared and "train_test_split_type" not in changes:
        changes["train_test_split_type"] = "automatic"

    non_name = set(body) - {"name"}
    if non_name and setup.is_unassigned:
        raise SetupError(409, "The Unassigned setup can only be renamed")
    if non_name and setup.is_locked:
        raise SetupError(409, "A locked setup can only be renamed")

    if "label_category_id" in body:
        category = _get_outcome_for_extraction(
            body["label_category_id"], setup.feature_extraction, user_id
        )
        changes["label_category_id"] = category.id

    for key, value in changes.items():
        setattr(setup, key, value)
    setup.save_to_db()
    return setup


def lock_setup(setup_id, user_id):
    """Lock a draft. Returns ``(setup, removed_unlabelled_patients)``.

    A rejected lock persists nothing.
    """
    setup = get_owned_setup(setup_id, user_id)
    if setup.is_unassigned:
        raise SetupError(409, "The Unassigned setup can't be locked")
    if setup.is_locked:
        raise SetupError(409, "Analysis setup is already locked")

    category = setup.label_category
    if category is None:
        raise SetupError(400, "Setup can't be locked", ["No outcome selected"])

    labelled = _complete_label_patients(category)
    details = []
    removed = 0

    if setup.data_splitting_type == DATA_SPLITTING_TYPES.FULLDATASET.value:
        training = [
            p
            for p in get_extraction_patients(setup.feature_extraction)
            if p in labelled
        ]
        test = None
        if not training:
            details.append("No patient of the extraction has a complete label")
    else:
        original_training = list(setup.training_patients or [])
        original_test = list(setup.test_patients or [])
        if set(original_training) & set(original_test):
            details.append("Training and test patients overlap")
        training = [p for p in original_training if p in labelled]
        test = [p for p in original_test if p in labelled]
        removed = len(original_training) - len(training)
        removed += len(original_test) - len(test)
        if not training:
            details.append("No training patient with a complete label")
        if not test:
            details.append("No test patient with a complete label")

    if details:
        raise SetupError(400, "Setup can't be locked", details)

    now = _utcnow()
    setup.training_patients = training
    setup.test_patients = test
    setup.locked_at = now
    # Keep the collections' legacy split columns in step with the final split
    for collection in setup.collections:
        collection.apply_setup(setup)
    if category.locked_at is None:
        category.locked_at = now
    db.session.add(category)
    setup.save_to_db()
    logger.info(
        "Locked analysis setup %s (removed %d unlabelled patients)", setup.id, removed
    )
    return setup, removed


def copy_setup(setup_id, body, user_id) -> dict:
    source = get_owned_setup(setup_id, user_id)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        raise SetupError(400, "A JSON object is required")
    if source.is_unassigned:
        raise SetupError(409, "The Unassigned setup can't be copied")

    target = get_owned_extraction(body.get("feature_extraction_id"), user_id)
    if target.album_id != source.feature_extraction.album_id:
        raise SetupError(400, "Target extraction belongs to another album")

    include_collections = body.get("include_collections", False)
    if not isinstance(include_collections, bool):
        raise SetupError(400, "include_collections must be a boolean")
    name = (
        _validate_name(body["name"])
        if body.get("name") is not None
        else copy_name(source.name)
    )

    target_patients = get_extraction_patients(target)
    target_set = set(target_patients)

    def _restrict(patients):
        if patients is None:
            return None
        return [p for p in patients if p in target_set]

    full_dataset = source.data_splitting_type == DATA_SPLITTING_TYPES.FULLDATASET.value
    training = _restrict(source.training_patients)
    test = None if full_dataset else _restrict(source.test_patients)
    split_patients = set(source.training_patients or [])
    if not full_dataset:
        split_patients |= set(source.test_patients or [])

    new_setup = AnalysisSetup(
        user_id=user_id,
        feature_extraction_id=target.id,
        label_category_id=source.label_category_id,
        name=name,
        kind=ANALYSIS_SETUP_KINDS.STANDARD.value,
        mixed_splits=False,
        data_splitting_type=source.data_splitting_type,
        train_test_split_type=source.train_test_split_type,
        training_patients=training,
        test_patients=test,
        copied_from_setup_id=source.id,
    )
    db.session.add(new_setup)
    db.session.flush()

    copied_collections = []
    dropped_features = 0
    if include_collections:
        source_collections = sorted(source.collections, key=lambda c: c.id)
        available = (
            set(get_extraction_feature_ids(target)) if source_collections else set()
        )
        for collection in source_collections:
            # Clinical feature IDs have no radiomics separator: always kept
            kept = [
                f
                for f in collection.feature_ids
                if FEATURE_ID_SEPARATOR not in f or f in available
            ]
            dropped_features += len(collection.feature_ids) - len(kept)
            if not kept:
                # Nothing of it exists in the target extraction: not copied
                continue
            new_collection = FeatureCollection.in_setup(
                collection.name, target.id, kept, new_setup
            )
            db.session.add(new_collection)
            copied_collections.append(new_collection)

    db.session.commit()

    return {
        "setup": new_setup.to_dict(),
        "dropped_patients": len(split_patients - target_set),
        "new_patients": len(target_set - split_patients),
        "collections": [
            c.format_collection(with_values=True) for c in copied_collections
        ],
        "dropped_features": dropped_features,
    }


def delete_setup(setup_id, user_id, delete_outcome=False) -> dict:
    """Delete the setup with its collections, models and model files. With
    ``delete_outcome``, also delete its outcome (and labels) when no other
    setup or model uses it; ``deleted.outcome`` (only then) says whether it was
    deleted."""
    setup = get_owned_setup(setup_id, user_id)

    collection_ids = [c.id for c in setup.collections]
    # Models of the setup, plus models of another setup that use one of its
    # collections (backfilled outcome-less models): the cascade deletes those too
    model_filter = Model.setup_id == setup.id
    if collection_ids:
        model_filter = db.or_(
            model_filter, Model.feature_collection_id.in_(collection_ids)
        )
    models = Model.query.filter(model_filter).all()
    model_paths = [m.model_path for m in models if m.model_path]

    category = setup.label_category
    db.session.delete(setup)
    db.session.flush()

    outcome_deleted = False
    if category is not None:
        if delete_outcome and not _outcome_in_use(category):
            Label.query.filter_by(label_category_id=category.id).delete()
            db.session.delete(category)
            outcome_deleted = True
        else:
            unlock_outcome_if_unused(category)

    db.session.commit()

    # Remove model files only once the rows are gone
    for model_path in model_paths:
        try:
            os.unlink(model_path)
        except FileNotFoundError:
            pass

    deleted = {"collections": len(collection_ids), "models": len(models)}
    if delete_outcome:
        deleted["outcome"] = outcome_deleted
    return {"deleted": deleted}


def _outcome_in_use(category) -> bool:
    """Whether any setup (of any extraction) or model still uses ``category``:
    the model foreign key cascades, so deleting the outcome would delete them."""
    return (
        AnalysisSetup.query.filter(
            AnalysisSetup.label_category_id == category.id
        ).count()
        > 0
        or Model.query.filter(Model.label_category_id == category.id).count() > 0
    )


def unlock_outcome_if_unused(category) -> None:
    """The outcome lock protects the labels of locked setups: once no locked
    setup uses ``category`` anymore, its labels can be edited again. Call after
    the setups are deleted (flushed); the caller commits."""
    if category.locked_at is None:
        return
    still_locked = AnalysisSetup.query.filter(
        AnalysisSetup.label_category_id == category.id,
        AnalysisSetup.locked_at.isnot(None),
    ).count()
    if not still_locked:
        category.locked_at = None


def setup_ground_truth(setup, patients=None):
    """Ground-truth rows ``[patient_id, *outcome_values]`` read from the DB
    ``Label`` rows of the setup's outcome (never from the client), for
    ``patients`` (default: the setup's training + test patients). Patients
    without a complete label are left out."""
    label_category = setup.label_category
    columns = outcome_columns(label_category.label_type)
    if patients is None:
        patients = (setup.training_patients or []) + (setup.test_patients or [])
    wanted = set(patients)

    gt = []
    for label in Label.find_by_label_category(label_category.id):
        if label.patient_id not in wanted:
            continue
        if not is_complete_label(label.label_content, label_category.label_type):
            continue
        gt.append(
            [label.patient_id, *[label.label_content[column] for column in columns]]
        )
    return gt
