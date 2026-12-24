"""
Celery tasks for running and finalizing feature extractions
"""

import json
import os
import logging
import re
import shutil
import socket
import tempfile
import traceback
from multiprocessing import current_process
from pathlib import Path
import joblib
import requests
import warnings

try:
    import debugpy
except ImportError:
    debugpy = None

from typing import Dict, Any, Optional

from flask_socketio import SocketIO
from celery import Celery
from celery import states as celerystates
from celery.exceptions import SoftTimeLimitExceeded
from celery.signals import celeryd_after_setup
from zipfile import ZipFile

from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV
from ttictoc import tic, toc

from quantimage2_backend_common.const import FAKE_SCORER_KEY, TRAINING_PHASES
from quantimage2_backend_common.feature_storage import store_features
from quantimage2_backend_common.flask_init import create_app
from quantimage2_backend_common.models import (
    FeatureExtractionTask,
    db,
    FeatureExtraction,
    Model,
)
from quantimage2_backend_common.kheops_utils import get_token_header
from quantimage2_backend_common.utils import (
    get_socketio_body_feature_task,
    MessageType,
    task_status_message,
    fetch_extraction_result,
    send_extraction_status_message,
    format_model,
)

from okapy.config import load_config, migrate_legacy_config
from okapy.pipeline import build_extraction_pipeline

from utils import (
    calculate_training_metrics,
    run_bootstrap,
    calculate_test_metrics,
    get_model_path,
    compute_feature_importance,
    compute_predictions,
    compute_risk_scores,
    validate_metrics_no_nan,
    fake_score,
    fit_grid_search,
    resolve_n_jobs,
    TrainingDataError,
    check_survival_test_set_has_events,
)

warnings.filterwarnings("ignore", message="Failed to parse headers")

from quantimage2_backend_common.kheops_utils import endpoints

# Setup Debugger
if debugpy and "DEBUGGER_IP" in os.environ and os.environ["DEBUGGER_IP"] != "":
    try:
        debugpy.listen((os.environ["DEBUGGER_IP"], int(os.environ["DEBUGGER_PORT"])))
    except Exception:
        logging.warning("Could not start debugpy listener")


celery = Celery(
    "tasks",
    backend=os.environ["CELERY_RESULT_BACKEND"],
    broker=os.environ["CELERY_BROKER_URL"],
)
celery.conf.accept_content = ["pickle", "json"]

# Study download tuning. The read timeout applies between chunks rather than to
# the whole transfer, so it can stay well under the task's own time limits: it
# is there to release a worker slot held by a stalled PACS connection, not to
# cap how long a large study may take.
DOWNLOAD_CONNECT_TIMEOUT = 30
DOWNLOAD_READ_TIMEOUT = 300
DOWNLOAD_CHUNK_SIZE = 1024 * 1024

# Training time limits. When the soft limit is reached, SoftTimeLimitExceeded
# is raised inside train_model and reported as a failed training; the hard
# limit kills the process if it does not stop in time.
TRAINING_SOFT_TIME_LIMIT = int(os.environ.get("TRAINING_SOFT_TIME_LIMIT", 21600))
TRAINING_TIME_LIMIT = int(
    os.environ.get("TRAINING_TIME_LIMIT", TRAINING_SOFT_TIME_LIMIT + 600)
)

# Hard limit of the short extraction status callbacks. They inherit
# task_acks_late, so they must stay below the broker visibility_timeout or a
# hung run would be redelivered (#54).
CALLBACK_TIME_LIMIT = 600


@celeryd_after_setup.connect
def setup(sender, instance, **kwargs):
    """
    Run once the Celery worker has started.

    Initialize the Flask-SocketIO instance.
    """

    # Backend client
    global socketio

    socketio = SocketIO(message_queue=os.environ["SOCKET_MESSAGE_QUEUE"])

    # Create basic Flask app and push an app context to allow DB operations
    flask_app = create_app()
    flask_app.app_context().push()


# acks_late=False: the message is acknowledged when the training starts, so
# Redis never redelivers a long training past its visibility timeout and runs
# it twice (#54). A training lost in a worker crash is not re-run; the user
# resubmits it.
@celery.task(
    name="quantimage2tasks.train",
    bind=True,
    acks_late=False,
    soft_time_limit=TRAINING_SOFT_TIME_LIMIT,
    time_limit=TRAINING_TIME_LIMIT,
)
def train_model(
    self,
    *,
    feature_extraction_id,
    collection_id,
    album,
    feature_selection,
    feature_names,
    pipeline,
    parameter_grid,
    estimator_step,
    scoring,
    refit_metric,
    cv,
    n_jobs,
    X_train,
    X_test,
    label_category,
    data_splitting_type,
    train_test_splitting_type,
    training_patients,
    test_patients,
    y_train_encoded,
    y_test_encoded,
    is_train_test,
    random_seed,
    training_id,
    user_id,
    setup_id=None,
):
    db.session.commit()

    # TODO - This is a hack, would be best to find a better solution such as Dask
    current_process()._config["daemon"] = False

    tic()

    # Add fake scorer for progress monitoring
    scoring = {
        **scoring,
        FAKE_SCORER_KEY: make_scorer(fake_score, training_id=training_id),
    }

    try:
        # A survival test set without events can't be evaluated: fail before
        # spending the grid search on it
        if is_train_test and label_category.label_type == "Survival":
            check_survival_test_set_has_events(
                y_test_encoded,
                len(test_patients) if test_patients else len(y_test_encoded),
            )

        # Split the cores between the worker's training slots (-1 → auto)
        n_jobs = resolve_n_jobs(n_jobs)

        # Run grid search on the defined pipeline & search space
        grid = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring=scoring,
            refit=refit_metric,
            cv=cv,
            n_jobs=n_jobs,
            return_train_score=False,
            verbose=100,
        )

        fitted_model = fit_grid_search(grid, X_train, y_train_encoded)

        elapsed = toc()

        print(f"Fitting the model took {elapsed}")

        # Remove references to "fake" scorer in the fitted model for serialization & metrics calculation
        fitted_model.cv_results_ = {
            k: fitted_model.cv_results_[k]
            for k in fitted_model.cv_results_
            if not re.match(rf".*{FAKE_SCORER_KEY}$", k)
        }
        del fitted_model.scorer_[FAKE_SCORER_KEY]
        del fitted_model.scoring[FAKE_SCORER_KEY]

        # Calculate Training Metrics
        training_metrics = calculate_training_metrics(
            fitted_model.best_index_,
            fitted_model.cv_results_,
            scoring,
            random_seed,
        )

        test_metrics = None
        test_bootstrap_values = None
        test_scores_values = None
        test_feature_importances = None
        # Train/test only - Perform Bootstrap on the Test set
        if is_train_test:
            tic()
            socket_io = SocketIO(message_queue=os.environ["SOCKET_MESSAGE_QUEUE"])
            scores, n_bootstrap = run_bootstrap(
                X_test,
                y_test_encoded,
                fitted_model,
                random_seed,
                scoring,
                training_id=training_id,
                socket_io=socket_io,
                n_bootstrap=100,
            )
            elapsed = toc()
            print(f"Running bootstrap took {elapsed}")

            # Emit "saving" phase IMMEDIATELY after bootstrap so the frontend
            # shows "Saving Model..." during the remaining post-bootstrap work
            # (feature importance, model dump, DB save) instead of being stuck
            # at "Testing Model (100%)".
            socket_io.emit(
                MessageType.TRAINING_STATUS.value,
                {
                    "training-id": training_id,
                    "phase": TRAINING_PHASES.SAVING.value,
                },
            )

            test_metrics, test_bootstrap_values = calculate_test_metrics(
                scores, scoring, random_seed
            )

            test_scores_values = scores

            # NaN metrics mean the test set was too small for the survival
            # bootstrap: fail before computing anything else or saving a model
            validate_metrics_no_nan(
                test_metrics,
                test_bootstrap_values,
                test_scores_values,
                n_test_patients=len(test_patients) if test_patients else 0,
            )

            tic()
            test_feature_importances = compute_feature_importance(
                X_test,
                y_test_encoded,
                fitted_model.best_estimator_,
                fitted_model.scoring,
                label_category.label_type,
                random_seed,
                n_jobs=n_jobs,
            )
            elapsed = toc()
            print(f"[TIMING] Computing feature importance took {elapsed:.2f}s")

        # Save model in the DB
        classifier_class = fitted_model.best_params_[estimator_step]

        # Best algorithm - Check underlying estimator class name if a CalibratedClassifierCV was used
        best_algorithm = (
            classifier_class.__class__.__name__
            if not hasattr(classifier_class, "estimator")
            else classifier_class.estimator.__class__.__name__
        )
        best_normalization = fitted_model.best_params_[
            "preprocessor"
        ].__class__.__name__

        model_path = get_model_path(
            user_id,
            album["album_id"],
            label_category.label_type,
        )

        # Persist model in DB and on disk (pickle it)
        tic()
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(fitted_model, model_path)
        elapsed = toc()
        print(f"[TIMING] joblib.dump (model to disk) took {elapsed:.2f}s")

        # Generate model name (for now)
        file, ext = os.path.splitext(os.path.basename(model_path))
        model_name = f"{album['name']}_{file}"

        # Get all other metadata for the model to be saved in the DB
        training_validation = "Repeated Stratified K-Fold Cross-Validation"
        training_validation_params = {"k": cv.cvargs["n_splits"], "n": cv.n_repeats}
        test_validation = "Bootstrap" if is_train_test else None
        test_validation_params = {"n": n_bootstrap} if is_train_test else None

        # Get test and train predictions for db
        tic()
        if label_category.label_type == "Classification":
            test_predictions, test_predictions_probabilities = compute_predictions(
                X_test, fitted_model, test_patients
            )

            # NOTE: train_predictions computation commented out for performance
            # (saving large JSON to DB was causing slowness at 100% test phase).
            # Kept for reference in case we need to re-enable it in the future.
            # train_predictions, train_predictions_probabilities = compute_predictions(
            #     X_train, fitted_model, training_patients
            # )
            train_predictions = None
            train_predictions_probabilities = None
        else:
            # For survival models, compute hazard values instead of predictions, no compute probabilities
            test_predictions_probabilities = None
            train_predictions_probabilities = None
            test_predictions = compute_risk_scores(X_test, fitted_model, test_patients)
            # NOTE: train risk scores computation commented out for performance
            # train_predictions = compute_risk_scores(
            #     X_train, fitted_model, training_patients
            # )
            train_predictions = None
        elapsed = toc()
        print(f"[TIMING] compute_predictions/risk_scores took {elapsed:.2f}s")

        db_model = Model(
            model_name,
            best_algorithm,
            data_splitting_type,
            train_test_splitting_type,
            f"{training_validation} ({training_validation_params['k']} folds, {training_validation_params['n']} repetitions)",
            (
                f"{test_validation} ({test_validation_params['n']} repetitions)"
                if test_validation
                else None
            ),
            best_normalization,
            feature_selection,
            feature_names,
            training_patients,
            test_patients,
            model_path,
            training_metrics,
            test_metrics,
            test_predictions,
            test_predictions_probabilities,
            train_predictions,
            train_predictions_probabilities,
            test_bootstrap_values,
            test_scores_values,
            test_feature_importances,
            user_id,
            album["album_id"],
            label_category.id,
            feature_extraction_id,
            collection_id,
            setup_id=setup_id,
        )
        tic()
        try:
            db_model.save_to_db()
        except Exception:
            # e.g. the analysis setup was deleted during training: don't leave
            # a model file without a row behind
            db.session.rollback()
            try:
                os.unlink(model_path)
            except FileNotFoundError:
                pass
            raise
        elapsed = toc()
        print(f"[TIMING] save_to_db took {elapsed:.2f}s")

        tic()
        socketio_body = {
            "training-id": training_id,
            "complete": True,
            "model": format_model(db_model),
        }
        elapsed = toc()
        print(f"[TIMING] format_model took {elapsed:.2f}s")
    except TrainingDataError as e:
        # User-fixable problem: show the message, not a traceback
        socketio_body = {
            "training-id": training_id,
            "failed": True,
            "error": str(e),
        }
        logging.error(e, exc_info=True)
    except Exception as e:
        socketio_body = {
            "training-id": training_id,
            "failed": True,
            "error": traceback.format_exc(),
        }
        logging.error(e, exc_info=True)
    finally:
        socketio.emit(MessageType.TRAINING_STATUS.value, socketio_body)
        db.session.remove()


@celery.task(
    name="quantimage2tasks.extract",
    bind=True,
    time_limit=7200,  # Hard limit: 2 hours - task will be killed after this
    soft_time_limit=6600,  # Soft limit: 1 hour 50 minutes - SoftTimeLimitExceeded exception raised
    track_started=True,  # Update task state to STARTED immediately when task begins execution
)
def run_extraction(
    self,
    feature_extraction_id,
    user_id,
    feature_extraction_task_id,
    study_uid,
    album_id,
    album_name,
    album_token,
    config_path,
    rois,
):
    # Tracked outside the try block so that the finally can always remove the
    # downloaded study, including when the task is terminated by a cancellation.
    dicom_dir = None

    try:

        current_step = 1
        steps = 2

        db.session.commit()

        # Affect celery task ID to task (if needed)
        print(f"Getting Feature Extraction Task with id {feature_extraction_task_id}")
        feature_extraction_task = FeatureExtractionTask.find_by_id(
            feature_extraction_task_id
        )

        feature_extraction = FeatureExtraction.find_by_id(feature_extraction_id)

        # Early exit if extraction was cancelled before we start
        if not feature_extraction:
            print(
                f"Feature extraction {feature_extraction_id} not found (cancelled), aborting task"
            )
            return {
                "feature_extraction_task_id": feature_extraction_task_id,
                "current": steps,
                "total": steps,
                "completed": steps,
                "status_message": "Cancelled",
            }

        if not feature_extraction_task:
            raise Exception("Didn't find the task in the DB!!!")

        if not feature_extraction_task.task_id:
            feature_extraction_task.task_id = self.request.id
            feature_extraction_task.save_to_db()

        # Status update - DOWNLOAD
        status_message = "Fetching DICOM files"
        update_progress(
            self,
            feature_extraction_id,
            feature_extraction_task_id,
            current_step,
            steps,
            status_message,
        )

        # Check again before downloading (user might cancel during status update)
        feature_extraction = FeatureExtraction.find_by_id(feature_extraction_id)
        if not feature_extraction:
            print(
                f"Feature extraction {feature_extraction_id} not found (cancelled), aborting before download"
            )
            return {
                "feature_extraction_task_id": feature_extraction_task_id,
                "current": steps,
                "total": steps,
                "completed": steps,
                "status_message": "Cancelled",
            }

        # Download study and write files to directory
        dicom_dir = download_study(album_token, study_uid, album_id)

        # Downloading a study can take a while on a large album, so check once
        # more before starting the extraction itself - that is the expensive
        # part, and the only cancellation check left after it is the revoke.
        feature_extraction = FeatureExtraction.find_by_id(feature_extraction_id)
        if not feature_extraction:
            print(
                f"Feature extraction {feature_extraction_id} not found (cancelled), aborting after download"
            )
            return {
                "feature_extraction_task_id": feature_extraction_task_id,
                "current": steps,
                "total": steps,
                "completed": steps,
                "status_message": "Cancelled",
            }

        # Extract all the features
        features = extract_all_features(
            self,
            dicom_dir,
            config_path,
            rois,
            feature_extraction_id,
            feature_extraction_task_id=feature_extraction_task_id,
            current_step=current_step,
            steps=steps,
            album_name=album_name,
        )

        # Save the features
        store_features(
            feature_extraction_task_id,
            feature_extraction_id,
            features,
        )

        # Extraction is complete
        status_message = "Extraction Complete"

        # TODO Find a better way to do this, not from the task level hopefully
        # Check if parent is done (skip if extraction was cancelled/deleted)
        if feature_extraction:
            extraction_status = fetch_extraction_result(
                celery, feature_extraction.result_id
            )

        return {
            "feature_extraction_task_id": feature_extraction_task_id,
            "current": steps,
            "total": steps,
            "completed": steps,
            "status_message": status_message,
        }
    except Exception as e:

        # A cancelled extraction arrives here as SoftTimeLimitExceeded, because
        # the task was revoked with SIGUSR1, and its row has already been
        # deleted - there is nothing left to report a failure against. The same
        # exception is raised when the task's own soft_time_limit is reached,
        # and that extraction does still exist, so it is reported like any other
        # failure. The finally block cleans up the download either way.
        if isinstance(e, SoftTimeLimitExceeded):
            db.session.rollback()
            if FeatureExtraction.find_by_id(feature_extraction_id) is None:
                print(
                    f"Feature extraction task {feature_extraction_task_id} "
                    f"terminated (extraction cancelled)"
                )
                raise

        logging.error(e)

        current_step = 0
        status_message = "Failure!"
        print(
            f"Feature extraction task {feature_extraction_task_id} - {current_step}/{steps} - {status_message}"
        )

        meta = {
            "exc_type": type(e).__name__,
            "exc_message": traceback.format_exc().split("\n"),
            "feature_extraction_task_id": feature_extraction_task_id,
            "current": current_step,
            "total": steps,
            "status_message": status_message,
        }

        update_task_state(self, celerystates.FAILURE, meta)

        print("PROBLEM WHEN EXTRACTING STUDY WITH UID  " + study_uid)

        raise e

    finally:
        # Always remove the downloaded study. It used to be deleted only on the
        # success path, so every failed or cancelled task leaked an unzipped
        # DICOM study into the worker's temp directory.
        if dicom_dir:
            shutil.rmtree(dicom_dir, True)

        db.session.remove()


@celery.task(
    name="quantimage2tasks.finalize_extraction",
    bind=True,
    time_limit=CALLBACK_TIME_LIMIT,
)
def finalize_extraction(task, results, feature_extraction_id):
    send_extraction_status_message(
        feature_extraction_id, celery, socketio, send_extraction=True
    )
    db.session.remove()


@celery.task(
    name="quantimage2tasks.finalize_extraction_task",
    bind=True,
    time_limit=CALLBACK_TIME_LIMIT,
)
def finalize_extraction_task(
    task, result, feature_extraction_id, feature_extraction_task_id
):
    # Send Socket.IO message
    socketio_body = get_socketio_body_feature_task(
        task.request.id,
        feature_extraction_task_id,
        celerystates.SUCCESS,
        "Extraction Complete",
    )

    # Send Socket.IO message to clients about task
    socketio.emit(MessageType.FEATURE_TASK_STATUS.value, socketio_body)

    # Send Socket.IO message to clients about extraction
    send_extraction_status_message(feature_extraction_id, celery, socketio)

    db.session.remove()


def update_progress(
    task: celery.Task,
    feature_extraction_id: int,
    feature_extraction_task_id: int,
    current_step: int,
    steps: int,
    status_message: str,
) -> None:
    """
    Update the progress of a feature extraction Task

    :param task: The Celery Task associated with the Feature Extraction Task
    :param feature_extraction_id: The ID of the Feature Extraction to update (can include several tasks)
    :param feature_extraction_task_id: The ID of the specific Feature Task to update
    :param current_step: The current step (out of N steps) in the extraction process
    :param steps: The total number of steps in the extraction process
    :param status_message: The status message to show for the task (Downloading, Converting, etc.)
    :returns: None
    """
    print(
        f"Feature extraction task {feature_extraction_task_id} - {current_step}/{steps} - {status_message}"
    )

    # TODO : Make this an enum
    status = "PROGRESS"

    meta = {
        "task_id": task.request.id,
        "feature_extraction_task_id": feature_extraction_task_id,
        "current": current_step,
        "total": steps,
        "completed": current_step - 1,
        "status_message": status_message,
    }

    # Update task state in Celery
    update_task_state(task, status, meta)

    # Send Socket.IO message
    socketio_body = get_socketio_body_feature_task(
        task.request.id,
        feature_extraction_task_id,
        status,
        task_status_message(current_step, steps, status_message),
    )

    # Send Socket.IO message to clients about task
    socketio.emit(MessageType.FEATURE_TASK_STATUS.value, socketio_body)

    # Send Socket.IO message to clients about extraction
    send_extraction_status_message(feature_extraction_id, celery, socketio)


def update_task_state(task: celery.Task, state: str, meta: Dict[str, Any]) -> None:
    """
    Update the State of a Celery Task

    :param task: The Celery Task to update
    :param state: DICOM Study UID
    :param meta: A Dictionary with state values
    :returns: None
    """
    task.update_state(state=state, meta=meta)


def download_study(token: str, study_uid: str, album_id: str) -> str:
    """ "
    Download a study and write all files to a directory

    :param token: Valid access token for the backend
    :param study_uid: The UID of the study to download
    :param album_id: The ID of the Kheops album to filter the output by
    :returns: Path to the directory of downloaded files
    """
    tmp_dir = tempfile.mkdtemp()
    zip_fd, tmp_file = tempfile.mkstemp(suffix=".zip")

    # Both temp paths exist before the caller ever sees them, so a failure or a
    # cancellation in the middle of the download has to be cleaned up here - the
    # caller has nothing to clean up yet.
    try:
        # fdopen takes ownership of the descriptor returned by mkstemp, so the
        # file is closed on every path out of this block.
        with os.fdopen(zip_fd, "wb") as zip_file:
            study_download_url = f"{endpoints.studies}/{study_uid}?accept=application/zip&album={album_id}"

            access_token = get_token_header(token)

            # Stream the study to disk rather than holding it in memory: a
            # single study is easily hundreds of MB, and the extraction worker
            # runs several of these at once. Writing it chunk by chunk also
            # gives the task somewhere to be interrupted when the extraction is
            # cancelled - a single read of the whole body cannot be.
            with requests.get(
                study_download_url,
                headers=access_token,
                stream=True,
                timeout=(DOWNLOAD_CONNECT_TIMEOUT, DOWNLOAD_READ_TIMEOUT),
            ) as response:
                # Without this, an HTTP error body is written to the ZIP and
                # only resurfaces later as a BadZipFile, hiding the real cause.
                response.raise_for_status()

                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    zip_file.write(chunk)

        # Unzip ZIP file
        with ZipFile(tmp_file, "r") as zipObj:
            for file in zipObj.namelist():
                if file.startswith("DICOM/"):
                    zipObj.extract(file, tmp_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, True)
        raise
    finally:
        # The ZIP is never needed once it has been extracted (or once the
        # download has failed), so drop it on every path.
        if os.path.exists(tmp_file):
            os.unlink(tmp_file)

    return tmp_dir


def get_bytes_from_file(filename):
    return open(filename, "rb").read()


def extract_all_features(
    task: celery.Task,
    dicom_dir: str,
    config_path: str,
    rois: list,
    feature_extraction_id: int,
    feature_extraction_task_id: Optional[int] = None,
    current_step: Optional[int] = None,
    steps: Optional[int] = None,
    album_name: Optional[str] = None,
):
    """Run the complete Okapy extraction pipeline for one DICOM study.

    A temporary working directory is created for conversion, preprocessing,
    and feature-backend outputs. It is removed automatically after the returned
    feature DataFrame has been materialized.
    """

    del album_name  # Currently unused.

    try:
        if feature_extraction_task_id is None or current_step is None or steps is None:
            raise ValueError(
                "extract_all_features requires feature_extraction_task_id, "
                f"current_step, and steps; got "
                f"{feature_extraction_task_id}, {current_step}, {steps}."
            )

        current_step += 1
        status_message = "Processing data"

        update_progress(
            task,
            feature_extraction_id,
            feature_extraction_task_id,
            current_step,
            steps,
            status_message,
        )

        legacy_config = load_config(config_path)
        config = migrate_legacy_config(legacy_config)
        pipeline = build_extraction_pipeline(config)

        # Extraction workspaces are large, so they live on the shared data
        # volume (QUANTIMAGE_WORK_DIR) rather than the container's own /tmp.
        # Create it if needed: tempfile raises if the directory is missing,
        # and the volume starts out empty on a fresh deployment.
        workspace_root = os.environ.get("QUANTIMAGE_WORK_DIR")
        if workspace_root:
            os.makedirs(workspace_root, exist_ok=True)

        with tempfile.TemporaryDirectory(
            prefix=f"quantimage-extraction-{feature_extraction_task_id}-",
            dir=workspace_root,
        ) as temporary_directory:
            work_dir = Path(temporary_directory)

            logging.info(
                "Running Okapy extraction in temporary workspace %s",
                work_dir,
            )

            features = pipeline.run(
                input_dir=Path(dicom_dir),
                work_dir=work_dir,
                labels=rois or None,
            )

            # Make sure the returned DataFrame is detached from any files in
            # the temporary workspace before it is deleted.
            features = features.copy(deep=True)

        logging.info(
            "Okapy extraction completed for feature task %s: %d feature rows.",
            feature_extraction_task_id,
            len(features),
        )

        return features

    except SoftTimeLimitExceeded:
        # The task was revoked because the extraction was cancelled, or it hit
        # its own soft time limit. Either way, let it propagate untouched: for a
        # cancellation the reporting below would emit a failure for an
        # extraction that no longer exists, and its status lookup would fail on
        # the deleted group result. run_extraction tells the two cases apart and
        # reports a real timeout from there.
        raise

    except Exception as e:
        logging.exception(
            "Feature extraction failed for task %s.",
            feature_extraction_task_id,
        )

        failed_step = 0
        status_message = "Failure!"

        meta = {
            "exc_type": type(e).__name__,
            "exc_message": traceback.format_exc().split("\n"),
            "feature_extraction_task_id": feature_extraction_task_id,
            "current": failed_step,
            "total": steps,
            "status_message": status_message,
        }

        update_task_state(
            task,
            celerystates.FAILURE,
            meta,
        )

        socketio_body = get_socketio_body_feature_task(
            task.request.id,
            feature_extraction_task_id,
            celerystates.FAILURE,
            task_status_message(
                failed_step,
                steps,
                status_message,
            ),
        )

        socketio.emit(
            MessageType.FEATURE_TASK_STATUS.value,
            socketio_body,
        )

        send_extraction_status_message(
            feature_extraction_id,
            celery,
            socketio,
        )

        raise

    finally:
        db.session.remove()
