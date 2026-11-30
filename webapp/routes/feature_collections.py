import io
from zipfile import ZipFile, ZIP_DEFLATED

from flask import Blueprint, jsonify, request, g, Response

from quantimage2_backend_common.models import (
    AnalysisSetup,
    FeatureExtraction,
    FeatureCollection,
)
from quantimage2_backend_common.const import (
    PET_MODALITY,
    FIRSTORDER_REPLACEMENT_SUV,
    FIRSTORDER_REPLACEMENT_INTENSITY,
    FIRSTORDER_PYRADIOMICS_PREFIX,
)
from service.analysis_setups import copy_name
from service.feature_extraction import get_studies_from_album, get_album_details
from service.feature_transformation import (
    MODALITY_FIELD,
    ROI_FIELD,
    transform_studies_collection_features_to_df,
    make_album_collection_file_name,
)
from .utils import validate_decorate, setup_id_query_param

# Define blueprint
bp = Blueprint("feature_collections", __name__)


@bp.before_request
def before_request():
    validate_decorate(request)


# Collection fields a client may change; the split and setup are fixed
PATCHABLE_COLLECTION_FIELDS = {"name", "feature_ids"}


def _find_owned_extraction(extraction_id):
    extraction = FeatureExtraction.find_by_id(extraction_id)
    if extraction is None or extraction.user_id != g.user:
        return None
    return extraction


def _find_owned_collection(feature_collection_id):
    """Collections have no owner column: ownership goes through the extraction."""
    collection = FeatureCollection.find_by_id(feature_collection_id)
    if (
        collection is None
        or _find_owned_extraction(collection.feature_extraction_id) is None
    ):
        return None
    return collection


def _check_target_setup(setup, extraction_id):
    """Error response if ``setup`` cannot receive collections of ``extraction_id``."""
    if setup is None:
        return jsonify({"error": "Analysis setup not found"}), 404
    # str(): the extraction ID may come from a JSON body as int or string
    if str(setup.feature_extraction_id) != str(extraction_id):
        return (
            jsonify(
                {"error": "Analysis setup belongs to a different feature extraction"}
            ),
            400,
        )
    if setup.is_unassigned or not setup.is_locked:
        return (
            jsonify({"error": "Analysis setup must be locked to hold collections"}),
            409,
        )
    return None


@bp.route("/feature-collections/new", methods=["POST"])
def feature_collections_new():
    if request.method == "POST":
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "A JSON object body is required"}), 400
        missing = [
            key
            for key in ("setupID", "featureExtractionID", "name", "featureIDs")
            if body.get(key) is None
        ]
        if missing:
            return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

        setup_id = body["setupID"]
        feature_extraction_id = body["featureExtractionID"]
        setup = AnalysisSetup.find_owned(setup_id, g.user)
        error = _check_target_setup(setup, feature_extraction_id)
        if error is not None:
            return error

        # The split is taken from the setup; body split fields are ignored
        collection = save_feature_collection_new(
            feature_extraction_id,
            body["name"],
            body["featureIDs"],
            setup,
        )

        return jsonify(collection.format_collection(with_values=True))


@bp.route("/feature-collections/extraction/<extraction_id>")
def feature_collections_by_extraction(extraction_id):
    if _find_owned_extraction(extraction_id) is None:
        return jsonify({"error": "Feature extraction not found"}), 404

    collections = FeatureCollection.find_by_extraction(extraction_id)

    setup_id, error = setup_id_query_param()
    if error is not None:
        return error
    if setup_id is not None:
        collections = [c for c in collections if c.setup_id == setup_id]

    # TODO - Maybe have another route for this, that returns just the collection objects (more standard)
    serialized_collections = list(map(lambda c: c.format_collection(), collections))
    return jsonify(serialized_collections)


@bp.route("/feature-collections/<feature_collection_id>/copy", methods=["POST"])
def copy_feature_collection(feature_collection_id):
    collection = _find_owned_collection(feature_collection_id)
    if collection is None:
        return jsonify({"error": "Feature collection not found"}), 404

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "A JSON object body is required"}), 400
    setup = AnalysisSetup.find_owned(body.get("setup_id"), g.user)
    error = _check_target_setup(setup, collection.feature_extraction_id)
    if error is not None:
        return error

    # Models are not copied: they were trained in the source setup
    copied = _new_collection_in_setup(
        copy_name(collection.name),
        collection.feature_extraction_id,
        list(collection.feature_ids),
        setup,
    )
    copied.save_to_db()

    return jsonify(copied.format_collection(with_values=True)), 201


@bp.route(
    "/feature-collections/<feature_collection_id>", methods=("GET", "PATCH", "DELETE")
)
def feature_collection(feature_collection_id):
    if request.method == "GET":
        return get_feature_collection(feature_collection_id)

    if request.method == "PATCH":
        return update_feature_collection(feature_collection_id)

    if request.method == "DELETE":
        return delete_feature_collection(feature_collection_id)


# Download features in CSV format
@bp.route("/feature-collections/<feature_collection_id>/download")
def download_collection_by_id(feature_collection_id):
    token = g.token

    # Get the feature collection from the DB
    feature_collection = FeatureCollection.find_by_id(feature_collection_id)

    # Get the feature extraction to process from the DB
    feature_extraction = FeatureExtraction.find_by_id(
        feature_collection.feature_extraction_id
    )

    # Get album name & list of studies
    album_name = get_album_details(feature_extraction.album_id, token)["name"]
    album_studies = get_studies_from_album(feature_extraction.album_id, token)

    # Transform the features into a DataFrame
    header, features_df = transform_studies_collection_features_to_df(
        feature_collection, album_studies
    )

    # Album : send back a zip file with CSV files separated by
    # - Modality : PT/CT features shouldn't be mixed for example
    # - ROI : Main tumor & metastases features shouldn't be mixed for example
    grouped_features = features_df.groupby([MODALITY_FIELD, ROI_FIELD])

    # Create ZIP file to return
    zip_buffer = io.BytesIO()
    with ZipFile(zip_buffer, "a", ZIP_DEFLATED, False) as zip_file:
        for group_name, group_data in grouped_features:
            group_csv_content = group_data.to_csv(index=False)

            # Replace "firstorder" with intensity or SUV (depending on the modality)
            # TODO - This could be done more elegantly/consistently further upstream
            replacement = (
                FIRSTORDER_REPLACEMENT_SUV
                if group_name[0] == PET_MODALITY
                else FIRSTORDER_REPLACEMENT_INTENSITY
            )
            group_csv_content = group_csv_content.replace(
                FIRSTORDER_PYRADIOMICS_PREFIX, replacement
            )

            group_file_name = f"features_album_{album_name.replace(' ', '-')}_collection_{feature_collection.name.replace(' ', '-')}_{'-'.join(group_name)}.csv"
            zip_file.writestr(group_file_name, group_csv_content)

    file_name = make_album_collection_file_name(album_name, feature_collection.name)

    return Response(
        zip_buffer.getvalue(),
        mimetype="application/zip",
        headers={
            "Content-disposition": f"attachment; filename={file_name}",
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


def _new_collection_in_setup(name, feature_extraction_id, feature_ids, setup):
    """Unsaved collection in ``setup``, with the setup's split."""
    collection = FeatureCollection(
        name,
        feature_extraction_id,
        feature_ids,
        setup.data_splitting_type,
        setup.train_test_split_type,
        setup.training_patients,
        setup.test_patients,
    )
    collection.setup_id = setup.id
    return collection


def save_feature_collection_new(feature_extraction_id, name, feature_ids, setup):
    # The same selection saved twice in one setup is deduplicated; the split
    # is fixed by the (locked) setup, so it needs no separate criterion.
    # feature_ids is compared in Python: MySQL never matches a JSON column
    # against a bound string, so an SQL equality filter would never dedupe.
    candidates = FeatureCollection.query.filter_by(
        name=name,
        feature_extraction_id=feature_extraction_id,
        setup_id=setup.id,
    ).all()
    collection = next((c for c in candidates if c.feature_ids == feature_ids), None)
    if collection is None:
        collection = _new_collection_in_setup(
            name, feature_extraction_id, feature_ids, setup
        )
        collection.save_to_db()

    return collection


def save_feature_collection(feature_extraction_id, name, feature_ids):
    # Find all FeatureValues corresponding to the supplied criteria
    collection, created = FeatureCollection.get_or_create(
        criteria={"name": name, "feature_extraction_id": feature_extraction_id},
        defaults={"name": name, "feature_extraction_id": feature_extraction_id},
    )

    collection.feature_ids = feature_ids
    collection.save_to_db()

    return collection


def get_feature_collection(feature_collection_id):
    collection = _find_owned_collection(feature_collection_id)

    if collection is None:
        return jsonify({"error": "Feature collection not found"}), 404

    return jsonify(collection.format_collection(with_values=True))


def update_feature_collection(feature_collection_id):
    collection = _find_owned_collection(feature_collection_id)

    if collection is None:
        return jsonify({"error": "Feature collection not found"}), 404

    changes = request.get_json(silent=True)
    if not isinstance(changes, dict):
        return jsonify({"error": "A JSON object body is required"}), 400
    disallowed = sorted(set(changes) - PATCHABLE_COLLECTION_FIELDS)
    if disallowed:
        return (
            jsonify(
                {"error": f"Only name and feature_ids can be changed: {disallowed}"}
            ),
            400,
        )

    collection.update(**changes)

    return jsonify(collection.format_collection(with_values=True))


def delete_feature_collection(feature_collection_id):
    if _find_owned_collection(feature_collection_id) is None:
        return jsonify({"error": "Feature collection not found"}), 404
    deleted_collection = FeatureCollection.delete_by_id(feature_collection_id)

    if deleted_collection is None:
        return jsonify({"error": "Feature collection not found"}), 404

    return jsonify(deleted_collection.format_collection(with_values=True))
