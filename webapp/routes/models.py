import os
import traceback
import csv
import json
import io
import math

import pandas as pd
import numpy as np
from pathvalidate import sanitize_filename
from sqlalchemy.orm import joinedload
from flask import Blueprint, jsonify, request, g, make_response, Response
from quantimage2_backend_common.models import (
    Model,
    LabelCategory,
    Album,
    Label,
    AnalysisSetup,
    FeatureCollection,
    FeatureExtraction,
)
from quantimage2_backend_common.utils import get_training_id, format_model
from routes.utils import validate_decorate, setup_id_query_param
from service.feature_extraction import get_album_details
from service.analysis_setups import setup_ground_truth
from service.machine_learning import train_model, model_compare_permuation_test
from sklearn.metrics import roc_curve

# Define blueprint
bp = Blueprint("models", __name__)


@bp.before_request
def before_request():
    validate_decorate(request)


DIFFERENT_SETUPS_ERROR = "Models belong to different analysis setups"


def _error(message, status):
    return jsonify({"error": message}), status


def _find_owned_extraction(extraction_id):
    extraction = FeatureExtraction.find_by_id(extraction_id)
    if extraction is None or extraction.user_id != g.user:
        return None
    return extraction


def _validate_training_request(body):
    """Return ``(setup, error_response)`` for a training request body."""
    setup_id = body.get("setup-id")
    if setup_id is None:
        return None, _error("setup-id is required", 400)

    setup = AnalysisSetup.find_owned(setup_id, g.user)
    if setup is None:
        return None, _error("Analysis setup not found", 404)

    extraction = _find_owned_extraction(body.get("extraction-id"))
    if extraction is None:
        return None, _error("Feature extraction not found", 404)

    collection_id = body.get("collection-id")
    collection = None
    if collection_id is not None:
        collection = FeatureCollection.find_by_id(collection_id)
        if (
            collection is None
            or _find_owned_extraction(collection.feature_extraction_id) is None
        ):
            return None, _error("Feature collection not found", 404)

    if setup.feature_extraction_id != extraction.id:
        return None, _error(
            "Analysis setup belongs to a different feature extraction", 400
        )

    # The body's album selects the clinical features and is stored on the model
    album = body.get("album")
    if not isinstance(album, dict) or album.get("album_id") != extraction.album_id:
        return None, _error("Album does not match the feature extraction", 400)

    if collection is not None and collection.setup_id != setup.id:
        return None, _error(
            "Feature collection does not belong to the analysis setup", 400
        )

    if setup.is_unassigned or not setup.is_locked:
        return None, _error("Analysis setup must be locked to train models", 409)

    return setup, None


def _find_scoped_models(model_ids):
    """Load models to compare/plot: each must exist and be the user's, and all
    must belong to one analysis setup. Returns ``(models, error_response)``."""
    models = []
    for model_id in model_ids:
        model = Model.find_by_id(model_id)
        if model is None or model.user_id != g.user:
            return None, _error(f"Model {model_id} not found", 404)
        models.append(model)

    if len({model.setup_id for model in models}) > 1:
        return None, _error(DIFFERENT_SETUPS_ERROR, 400)

    return models, None


def _different_split_model_ids(models):
    """IDs of models trained on another split than their setup's (legacy
    setups with mixed splits)."""
    flagged = []
    for model in models:
        setup = model.setup
        if setup is None:
            continue
        model_key = AnalysisSetup.split_key(
            model.data_splitting_type,
            model.training_patient_ids,
            model.test_patient_ids,
        )
        setup_key = AnalysisSetup.split_key(
            setup.data_splitting_type, setup.training_patients, setup.test_patients
        )
        if model_key != setup_key:
            flagged.append(model.id)
    return flagged


@bp.route("/models/<album_id>", methods=("GET", "POST"))
def models_by_album(album_id):

    if request.method == "GET":
        setup_id, error = setup_id_query_param()
        if error is not None:
            return error
        models = Model.find_by_album(album_id, g.user, setup_id=setup_id)
        formatted_models = list(map(lambda model: format_model(model), models))
        return jsonify(formatted_models)

    if request.method == "POST":
        # Outcome, labels and split come from the analysis setup; the
        # corresponding body fields (label-category-id, labels, data-splitting-type,
        # train-test-split-type, training-patients, test-patients) are ignored
        body = request.json

        setup, error = _validate_training_request(body)
        if error is not None:
            return error

        user_id = g.user

        feature_extraction_id = setup.feature_extraction_id
        collection_id = body.get("collection-id")
        studies = body["studies"]
        album = body["album"]
        feature_selection = None

        try:
            n_steps = train_model(
                extraction_id=feature_extraction_id,
                collection_id=collection_id,
                album=album,
                studies=studies,
                feature_selection=feature_selection,
                label_category=setup.label_category,
                data_splitting_type=setup.data_splitting_type,
                train_test_splitting_type=setup.train_test_split_type,
                training_patients=setup.training_patients,
                test_patients=setup.test_patients,
                gt=setup_ground_truth(setup),
                user_id=user_id,
                setup_id=setup.id,
            )

            training_id = get_training_id(
                feature_extraction_id, collection_id, setup_id=setup.id
            )

            return jsonify({"training-id": training_id, "n-steps": n_steps})

        except Exception as e:
            traceback.print_exc()
            error_message = {"error": str(e)}
            return make_response(jsonify(error_message), 500)


@bp.route("/models/<id>", methods=["DELETE"])
def model(id):
    the_model = Model.delete_by_id(
        id,
        options=(
            joinedload(Model.feature_extraction),
            joinedload(Model.label_category),
        ),
    )
    if the_model is None:
        return jsonify({"error": "Model not found"}), 404
    formatted_model = format_model(the_model)
    model_path = the_model.model_path
    try:
        os.unlink(model_path)
    except FileNotFoundError as e:
        pass
    return jsonify(formatted_model)


@bp.route("/models")
def models_by_user():
    albums = Model.find_by_user(g.user)
    return jsonify(albums)


@bp.route("/models/compare", methods=["POST"])
def compare_models():

    print("file in the models api")
    model_ids = json.loads(request.data)["model_ids"]
    models, error = _find_scoped_models(model_ids)
    if error is not None:
        return error
    model_comparison_df = model_compare_permuation_test(models)
    model_ids_string = [str(i) for i in model_ids]
    csv_filename = f"model_comparisons_{'_'.join(model_ids_string)}.csv"
    # Create a string buffer
    output = io.StringIO()

    model_comparison_df.insert(0, "model/model", model_comparison_df.index)
    # Write the DataFrame to the string buffer as CSV
    model_comparison_df.to_csv(output, index=False)

    # Get the CSV content as a string
    csv_content_string = output.getvalue()

    # Close StringIO to free up resources
    output.close()

    print("file content")
    print(csv_content_string)

    return Response(
        csv_content_string,
        mimetype="text/csv",
        headers={
            "Content-disposition": f"attachment; filename={csv_filename}",
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@bp.route("/models/compare-data", methods=["POST"])
def compare_models_data():

    print("model comparison data endpoint")
    model_ids = json.loads(request.data)["model_ids"]
    models, error = _find_scoped_models(model_ids)
    if error is not None:
        return error
    model_comparison_df = model_compare_permuation_test(models)

    # Convert DataFrame to dictionary for JSON response
    comparison_data = {
        "model_ids": model_ids,
        "comparison_matrix": model_comparison_df.to_dict("index"),
        "p_values": {},
        "warnings": {"different_split_model_ids": _different_split_model_ids(models)},
    }

    # Extract p-values for easier frontend access
    for i, model_id_1 in enumerate(model_ids):
        comparison_data["p_values"][f"model_{model_id_1}"] = {}
        for j, model_id_2 in enumerate(model_ids):
            p_value = model_comparison_df.iloc[i, j]
            comparison_data["p_values"][f"model_{model_id_1}"][
                f"model_{model_id_2}"
            ] = p_value

    print("comparison data:")
    print(comparison_data)

    return jsonify(comparison_data)


@bp.route("/models/<id>/plot-test-predictions", methods=["GET", "POST"])
def plot_test_predictions(id):
    if request.method == "POST":
        # Get additional model ID from request body
        print("Request JSON:", request.json)  # Debug print
        model_ids_data = request.json.get("model_ids", [])
        print("Model IDs data:", model_ids_data)  # Debug print

        # Handle both string and array formats
        if isinstance(model_ids_data, str):
            model_ids = [x.strip() for x in model_ids_data.split(",") if x.strip()]
        elif isinstance(model_ids_data, list):
            model_ids = [str(x).strip() for x in model_ids_data if str(x).strip()]
        else:
            model_ids = []
    else:
        model_ids = [x.strip() for x in id.split(",") if x.strip()]

    model_ids = [int(mid) for mid in model_ids]
    print("Final model_ids:", model_ids)  # Debug print

    _, error = _find_scoped_models(model_ids)
    if error is not None:
        return error

    # Check model type from first model to determine plot type
    first_model = Model.find_by_id(model_ids[0])
    if not first_model:
        return jsonify({"error": f"Model {model_ids[0]} not found"}), 404

    label_category = LabelCategory.find_by_id(first_model.label_category_id)
    if not label_category:
        return (
            jsonify(
                {"error": f"Label category {first_model.label_category_id} not found"}
            ),
            404,
        )
    is_survival = label_category.label_type == "Survival"

    if is_survival:
        return _get_survival_predictions_data(model_ids, "test")
    else:
        return _get_classification_predictions_data(model_ids, "test")


@bp.route("/models/<id>/plot-train-predictions", methods=["GET", "POST"])
def plot_train_predictions(id):
    if request.method == "POST":
        # Get additional model ID from request body
        print("Request JSON:", request.json)  # Debug print
        model_ids_data = request.json.get("model_ids", [])
        print("Model IDs data:", model_ids_data)  # Debug print

        # Handle both string and array formats
        if isinstance(model_ids_data, str):
            model_ids = [x.strip() for x in model_ids_data.split(",") if x.strip()]
        elif isinstance(model_ids_data, list):
            model_ids = [str(x).strip() for x in model_ids_data if str(x).strip()]
        else:
            model_ids = []
    else:
        # Handle GET request - split the URL parameter if it contains commas
        model_ids = [x.strip() for x in id.split(",") if x.strip()]

    # Convert model IDs to integers
    model_ids = [int(mid) for mid in model_ids]
    print("Final model_ids:", model_ids)  # Debug print

    _, error = _find_scoped_models(model_ids)
    if error is not None:
        return error

    # Check model type from first model to determine plot type
    first_model = Model.find_by_id(model_ids[0])
    if not first_model:
        return jsonify({"error": f"Model {model_ids[0]} not found"}), 404

    label_category = LabelCategory.find_by_id(first_model.label_category_id)
    if not label_category:
        return (
            jsonify(
                {"error": f"Label category {first_model.label_category_id} not found"}
            ),
            404,
        )
    is_survival = label_category.label_type == "Survival"

    if is_survival:
        return _get_survival_predictions_data(model_ids, "train")
    else:
        return _get_classification_predictions_data(model_ids, "train")


def _get_classification_predictions_data(model_ids, data_type="test"):
    """
    Helper function to extract classification prediction data for frontend plotting.

    Args:
        model_ids: List of model IDs
        data_type: 'test' or 'train'

    Returns:
        JSON response with prediction data for all models
    """
    models_data = []

    for model_id in model_ids:
        model = Model.find_by_id(model_id)
        if not model:
            return jsonify({"error": f"Model {model_id} not found"}), 404

        # Get the appropriate predictions based on data_type
        if data_type == "test":
            predictions = model.test_predictions
            probabilities = model.test_predictions_probabilities
            metrics = model.test_metrics
        else:  # train
            predictions = model.train_predictions
            probabilities = model.train_predictions_probabilities
            metrics = model.training_metrics

        # Create dictionary to store ground truth labels
        ground_truth = {}
        labels = Label.find_by_label_category(model.label_category_id)
        for label in labels:
            label_value = next(iter(label.label_content.values()))
            # Skip empty or None labels
            if label_value and label_value != "":
                try:
                    ground_truth[label.patient_id] = int(label_value)
                except ValueError:
                    print(
                        f"Warning: Could not convert label value '{label_value}' to int for patient {label.patient_id}"
                    )
                    continue

        # Prepare patient data for this model
        patients_data = []
        for patient_id in predictions.keys():
            pred = predictions[patient_id]["prediction"]
            prob = probabilities[patient_id]["probabilities"][1]
            gt = ground_truth.get(patient_id, None)

            if gt is not None:
                patients_data.append(
                    {
                        "patient_id": patient_id,
                        "probability": prob,
                        "prediction": pred,
                        "ground_truth": gt,
                    }
                )

        # Get AUC value
        auc_value = metrics.get("auc", {}).get("mean", 0) if metrics else 0

        # Add model data to response
        models_data.append(
            {
                "model_id": model_id,
                "model_name": f"Model {model_id}",
                "patients": patients_data,
                "auc": auc_value,
                "metrics": metrics,
                "data_type": data_type,
            }
        )

    return jsonify(models_data)


def _get_survival_predictions_data(model_ids, data_type="test"):
    """
    Helper function to extract survival prediction data for frontend plotting.

    Args:
        model_ids: List of model IDs
        data_type: 'test' or 'train'

    Returns:
        JSON response with prediction data for all models
    """
    models_data = []

    for model_id in model_ids:
        model = Model.find_by_id(model_id)
        if not model:
            return jsonify({"error": f"Model {model_id} not found"}), 404

        # Get the appropriate predictions based on data_type
        if data_type == "test":
            predictions = model.test_predictions
            metrics = model.test_metrics
        else:  # train
            predictions = model.train_predictions
            metrics = model.training_metrics

        # Create dictionary to store ground truth labels (Time and Event)
        ground_truth = {}
        labels = Label.find_by_label_category(model.label_category_id)
        for label in labels:
            # For survival: {"Time": "123.4", "Event": "1"}
            time_value = label.label_content.get("Time", "")
            event_value = label.label_content.get("Event", "")
            if time_value and event_value:
                try:
                    ground_truth[label.patient_id] = {
                        "time": float(time_value),
                        "event": int(event_value),
                    }
                except (ValueError, TypeError):
                    continue

        # Prepare patient data for this model
        patients_data = []
        for patient_id, pred_data in predictions.items():
            risk_score = pred_data.get("risk_score")
            gt = ground_truth.get(patient_id)

            if gt is not None and risk_score is not None:
                patients_data.append(
                    {
                        "patient_id": patient_id,
                        "risk_score": risk_score,
                        "time": gt["time"],
                        "event": gt["event"],
                    }
                )

        # Get C-index value (key is "c-index" as defined in survival.py scoring)
        c_index_value = metrics.get("c-index", {}).get("mean", 0) if metrics else 0

        # Add model data to response
        models_data.append(
            {
                "model_id": model_id,
                "model_name": f"Model {model_id}",
                "patients": patients_data,
                "c_index": c_index_value,
                "metrics": metrics,
                "data_type": data_type,
                "model_type": "survival",
            }
        )

    return jsonify(models_data)


def process_single_model_roc(model_id, data_type="test"):
    """
    Helper function to process ROC curve for a single model.

    Args:
        model_id: Integer model ID
        data_type: 'test' or 'train'

    Returns:
        Dictionary with ROC data or None if failed
    """
    try:
        model = Model.find_by_id(model_id)
        if not model:
            return None

        # Select prediction data based on type
        if data_type == "test":
            predictions = getattr(model, "test_predictions", None)
            probabilities = getattr(model, "test_predictions_probabilities", None)
            metrics = getattr(model, "test_metrics", None)
        else:  # train
            predictions = getattr(model, "train_predictions", None)
            probabilities = getattr(model, "train_predictions_probabilities", None)
            metrics = getattr(model, "training_metrics", None)

        if not predictions or not probabilities:
            return None

        # Get ground truth labels
        labels = Label.find_by_label_category(model.label_category_id)
        if not labels:
            return None

        ground_truth = {}
        for label in labels:
            try:
                label_value = next(iter(label.label_content.values()))
                # Skip empty or None labels
                if not label_value or label_value == "":
                    continue
                gt_value = int(label_value)
                if gt_value in [0, 1]:
                    ground_truth[label.patient_id] = gt_value
            except (ValueError, TypeError, StopIteration):
                continue

        if not ground_truth:
            return None

        # Extract and validate prediction data
        y_true, y_scores = [], []

        for patient_id in predictions.keys():
            gt = ground_truth.get(patient_id)
            if gt is None:
                continue

            prob_data = probabilities.get(patient_id, {})
            prob_list = prob_data.get("probabilities", [None, None])

            if len(prob_list) < 2:
                continue

            prob_positive = prob_list[1]

            try:
                prob_float = float(prob_positive)
                if not (0.0 <= prob_float <= 1.0):
                    prob_float = max(0.0, min(1.0, prob_float))

                if not math.isfinite(prob_float):
                    continue

                y_true.append(gt)
                y_scores.append(prob_float)

            except (ValueError, TypeError):
                continue

        # Validate sufficient data
        if len(y_true) < 2 or len(set(y_true)) < 2:
            return None

        # Calculate ROC curve
        try:
            y_true_array = np.array(y_true, dtype=np.int32)
            y_scores_array = np.array(y_scores, dtype=np.float64)

            fpr, tpr, thresholds = roc_curve(y_true_array, y_scores_array)

            from sklearn.metrics import auc

            auc_calculated = auc(fpr, tpr)

        except Exception as e:
            print(f"Error calculating ROC for model {model_id}: {e}")
            return None

        # Convert to JSON-safe format
        def numpy_to_json_safe(arr):
            result = []
            for val in arr:
                if np.isfinite(val):
                    result.append(float(val))
                else:
                    if np.isposinf(val):
                        result.append(1.0)
                    elif np.isneginf(val):
                        result.append(0.0)
                    else:
                        result.append(0.5)
            return result

        fpr_points = numpy_to_json_safe(fpr)
        tpr_points = numpy_to_json_safe(tpr)
        thresholds_points = numpy_to_json_safe(thresholds)

        # Get AUC from stored metrics if available
        auc_value = auc_calculated
        if metrics and "auc" in metrics:
            stored_auc = metrics["auc"].get("mean", auc_calculated)
            if 0.0 <= stored_auc <= 1.0:
                auc_value = stored_auc

        return {
            "model_id": model_id,
            "model_name": f"Model {model_id}",
            "fpr": fpr_points,
            "tpr": tpr_points,
            "thresholds": thresholds_points,
            "auc": float(auc_value),
            "n_samples": len(y_true),
            "n_positive": int(np.sum(y_true_array)),
            "n_negative": int(len(y_true_array) - np.sum(y_true_array)),
            "data_type": data_type,
        }

    except Exception as e:
        print(f"Error in process_single_model_roc for model {model_id}: {e}")
        return None


@bp.route("/models/<id>/roc-curve-test-data", methods=["GET", "POST"])
def get_roc_curve_test_data(id):
    """
    Generate ROC curve data for one or multiple trained radiomics models (test set).

    GET: Single model using model ID in URL
    POST: Multiple models using model_ids in request body
    """
    try:
        # Determine model IDs to process
        if request.method == "POST":
            # Multiple models from request body
            request_data = request.get_json() or {}
            model_ids_data = request_data.get("model_ids", [])

            # Handle different input formats
            if isinstance(model_ids_data, str):
                model_ids = [x.strip() for x in model_ids_data.split(",") if x.strip()]
            elif isinstance(model_ids_data, list):
                model_ids = [str(x).strip() for x in model_ids_data if str(x).strip()]
            else:
                return jsonify({"error": "Invalid model_ids format"}), 400

            # Convert to integers
            try:
                model_ids = [int(mid) for mid in model_ids]
            except ValueError:
                return jsonify({"error": "All model IDs must be valid integers"}), 400

            if not model_ids:
                return jsonify({"error": "No valid model IDs provided"}), 400

        else:
            # Single model from URL (GET request)
            try:
                model_ids = [int(id)]
            except ValueError:
                return jsonify({"error": f"Invalid model ID: {id}"}), 400

        # Limit number of models for performance
        if len(model_ids) > 10:
            return jsonify({"error": "Maximum 10 models allowed for comparison"}), 400

        _, error = _find_scoped_models(model_ids)
        if error is not None:
            return error

        roc_data = []

        # Process each model using your existing helper function
        for model_id in model_ids:
            try:
                model_roc = process_single_model_roc(model_id, data_type="test")
                if model_roc:
                    roc_data.append(model_roc)
                else:
                    # Add placeholder for failed model
                    roc_data.append(
                        {
                            "model_id": model_id,
                            "model_name": f"Model {model_id}",
                            "error": "Failed to process model",
                            "fpr": [0.0, 1.0],
                            "tpr": [0.0, 1.0],
                            "thresholds": [1.0, 0.0],
                            "auc": 0.0,
                            "n_samples": 0,
                        }
                    )
            except Exception as e:
                print(f"Error processing model {model_id}: {e}")
                roc_data.append(
                    {
                        "model_id": model_id,
                        "model_name": f"Model {model_id}",
                        "error": str(e),
                        "fpr": [0.0, 1.0],
                        "tpr": [0.0, 1.0],
                        "thresholds": [1.0, 0.0],
                        "auc": 0.0,
                        "n_samples": 0,
                    }
                )

        if not roc_data:
            return jsonify({"error": "No models could be processed"}), 400

        return jsonify(roc_data)

    except Exception as e:
        print(f"Unexpected error in ROC endpoint: {str(e)}")
        import traceback

        traceback.print_exc()
        return jsonify({"error": "Internal server error during ROC calculation"}), 500


@bp.route("/models/<id>/roc-curve-train-data", methods=["GET", "POST"])
def get_roc_curve_train_data(id):
    """Same logic but for training data"""
    try:
        # Same logic as test data but use 'train' data_type
        if request.method == "POST":
            request_data = request.get_json() or {}
            model_ids_data = request_data.get("model_ids", [])

            if isinstance(model_ids_data, str):
                model_ids = [x.strip() for x in model_ids_data.split(",") if x.strip()]
            elif isinstance(model_ids_data, list):
                model_ids = [str(x).strip() for x in model_ids_data if str(x).strip()]
            else:
                return jsonify({"error": "Invalid model_ids format"}), 400

            try:
                model_ids = [int(mid) for mid in model_ids]
            except ValueError:
                return jsonify({"error": "All model IDs must be valid integers"}), 400

            if not model_ids:
                return jsonify({"error": "No valid model IDs provided"}), 400
        else:
            try:
                model_ids = [int(id)]
            except ValueError:
                return jsonify({"error": f"Invalid model ID: {id}"}), 400

        if len(model_ids) > 10:
            return jsonify({"error": "Maximum 10 models allowed for comparison"}), 400

        _, error = _find_scoped_models(model_ids)
        if error is not None:
            return error

        roc_data = []

        for model_id in model_ids:
            try:
                model_roc = process_single_model_roc(model_id, data_type="train")
                if model_roc:
                    roc_data.append(model_roc)
                else:
                    roc_data.append(
                        {
                            "model_id": model_id,
                            "model_name": f"Model {model_id}",
                            "error": "Failed to process model",
                            "fpr": [0.0, 1.0],
                            "tpr": [0.0, 1.0],
                            "thresholds": [1.0, 0.0],
                            "auc": 0.0,
                            "n_samples": 0,
                        }
                    )
            except Exception as e:
                print(f"Error processing model {model_id}: {e}")
                roc_data.append(
                    {
                        "model_id": model_id,
                        "model_name": f"Model {model_id}",
                        "error": str(e),
                        "fpr": [0.0, 1.0],
                        "tpr": [0.0, 1.0],
                        "thresholds": [1.0, 0.0],
                        "auc": 0.0,
                        "n_samples": 0,
                    }
                )

        if not roc_data:
            return jsonify({"error": "No models could be processed"}), 400

        return jsonify(roc_data)

    except Exception as e:
        print(f"Unexpected error in training ROC endpoint: {str(e)}")
        import traceback

        traceback.print_exc()
        return (
            jsonify({"error": "Internal server error during training ROC calculation"}),
            500,
        )


@bp.route("/models/<id>/download-test-bootstrap-values")
def download_test_bootstrap_values(id):
    # Get the model
    model = Model.find_by_id(id)

    if not model:
        return jsonify({"error": "Model not found"}), 404

    # Get the test bootstrap values
    test_bootstrap_values = model.test_bootstrap_values

    # Convert JSON content to a list suitable for CSV file
    csv_content = []

    # Add header row (based on the number of bootstrap repetitions)
    n_bootstrap = len(list(test_bootstrap_values.values())[0])
    header_row = ["Metric", *[f"Repetition {n + 1}" for n in range(n_bootstrap)]]
    csv_content.append(header_row)

    # Iterate over the metrics and their bootstrapped means
    for metric_index, (metric, values) in enumerate(
        zip(test_bootstrap_values.keys(), test_bootstrap_values.values())
    ):
        row = [metric, *values]
        csv_content.append(row)

    # CSV file name
    album_id = model.feature_extraction.album_id
    album_details = get_album_details(album_id, g.token)
    model_suffix = album_details["name"]
    if model.feature_collection is not None:
        model_suffix = f"{model_suffix}_{model.feature_collection.name}"

    csv_filename = f"test_bootstrap_{model_suffix}_{model.best_algorithm}_{model.best_data_normalization}_{id}.csv"
    csv_filename = sanitize_filename(csv_filename, "_").replace(" ", "_")

    # Writing data into CSV format as String
    output = io.StringIO()
    csv_writer = csv.writer(output)
    csv_writer.writerows(csv_content)
    csv_content_string = output.getvalue()

    # Close StringIO to free up resources
    output.close()

    # Return the CSV content as a response
    return Response(
        csv_content_string,
        mimetype="text/csv",
        headers={
            "Content-disposition": f"attachment; filename={csv_filename}",
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@bp.route("/models/<id>/download-test-scores-values")
def download_test_scores_values(id):
    # Get the model
    model = Model.find_by_id(id)

    if not model:
        return jsonify({"error": "Model not found"}), 404

    # Get the test scores values
    test_scores_values = model.test_scores_values

    # Add header row (based on the number of bootstrap repetitions)
    header_row = [
        "Metric",
        *[f"Repetition {n + 1}" for n in range(len(test_scores_values))],
    ]

    df = pd.DataFrame.from_dict(test_scores_values).T.reset_index()
    df.columns = header_row

    # CSV file name
    album_id = model.feature_extraction.album_id
    album_details = get_album_details(album_id, g.token)
    model_suffix = album_details["name"]
    if model.feature_collection is not None:
        model_suffix = f"{model_suffix}_{model.feature_collection.name}"

    csv_filename = f"test_scores_{model_suffix}_{model.best_algorithm}_{model.best_data_normalization}_{id}.csv"
    csv_filename = sanitize_filename(csv_filename, "_").replace(" ", "_")

    # Create a string buffer
    output = io.StringIO()

    # Write the DataFrame to the string buffer as CSV
    df.to_csv(output, index=False)

    # Get the CSV content as a string
    csv_content_string = output.getvalue()

    # Close StringIO to free up resources
    output.close()

    # Return the CSV content as a response
    return Response(
        csv_content_string,
        mimetype="text/csv",
        headers={
            "Content-disposition": f"attachment; filename={csv_filename}",
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@bp.route("/models/<id>/download-feature-importances")
def download_feature_importances(id):
    # Get the model
    model = Model.find_by_id(id)

    if not model:
        return jsonify({"error": "Model not found"}), 404

    # Get the test scores values
    test_feature_importance = model.test_feature_importance

    if not test_feature_importance:
        df = pd.DataFrame(
            [
                {
                    "feature_importance_results": "Feature importance not saved for this model - please retrain."
                }
            ]
        ).T.reset_index()
    else:
        df = pd.DataFrame([model.test_feature_importance]).T.reset_index()
        df.columns = ["feature_name", "feature_importance_value"]

    # CSV file name
    album_id = model.feature_extraction.album_id
    album_details = get_album_details(album_id, g.token)
    model_suffix = album_details["name"]
    if model.feature_collection is not None:
        model_suffix = f"{model_suffix}_{model.feature_collection.name}"

    csv_filename = f"test_feature_importances_{model_suffix}_{model.best_algorithm}_{model.best_data_normalization}_{id}.csv"
    csv_filename = sanitize_filename(csv_filename, "_").replace(" ", "_")

    # Create a string buffer
    output = io.StringIO()

    # Write the DataFrame to the string buffer as CSV
    df.to_csv(output, index=False)

    # Get the CSV content as a string
    csv_content_string = output.getvalue()

    # Close StringIO to free up resources
    output.close()

    # Return the CSV content as a response
    return Response(
        csv_content_string,
        mimetype="text/csv",
        headers={
            "Content-disposition": f"attachment; filename={csv_filename}",
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@bp.route("/models/<id>/feature-importances")
def get_feature_importances(id):
    # Get the model
    model = Model.find_by_id(id)

    if not model:
        return jsonify({"error": "Model not found"}), 404

    # Get the test feature importance
    test_feature_importance = model.test_feature_importance

    if not test_feature_importance:
        return (
            jsonify(
                {
                    "error": "Feature importance not saved for this model - please retrain."
                }
            ),
            404,
        )

    # Convert to list of dictionaries for easier frontend consumption
    feature_importance_data = [
        {"feature_name": feature_name, "importance_value": importance_value}
        for feature_name, importance_value in test_feature_importance.items()
    ]

    # Sort by importance value in descending order
    feature_importance_data.sort(key=lambda x: x["importance_value"], reverse=True)

    return jsonify(
        {
            "feature_importances": feature_importance_data,
            "model_id": id,
            "algorithm": model.best_algorithm,
            "normalization": model.best_data_normalization,
        }
    )


@bp.route("/models/<id>/test-scores-values")
def get_test_scores_values(id):
    # Get the model
    model = Model.find_by_id(id)

    if not model:
        return jsonify({"error": "Model not found"}), 404

    # Get the test scores values
    test_scores_values = model.test_scores_values

    if not test_scores_values:
        return jsonify({"error": "Test scores not available for this model"}), 404

    return jsonify(
        {
            "model_id": id,
            "algorithm": model.best_algorithm,
            "normalization": model.best_data_normalization,
            "test_scores": test_scores_values,
        }
    )
