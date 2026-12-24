# QuantImage v2 - Backend

## Changelog

### 3.5.1

- **CoxPH trained only with 500 features or fewer (#55)** — Survival trainings on large collections could take 8–10 h because of the `CoxPHSurvivalAnalysis` candidate, whose fit time grows faster than p² (about 1,300 s per CV fold at 2,900 features, against 1.7 s for Coxnet). It is now a grid-search candidate only when the training uses at most `COXPH_MAX_FEATURES` (500) features; above that, only Coxnet and IPCRidge are trained and compared, and the backend logs a warning with the feature count. The count is the number of columns trained on, after one-hot encoding clinical features. Existing models are unaffected.
- **Survival method keys renamed** — Internal keys in `webapp/modeling/survival.py` now match their estimators: `coxph` (was `coxnet`) and `coxnet` (was `coxnet_elastic`). They are not part of the API or the DB.
- **Deploy notes** — Image tags bumped to 3.5.1. No database migration. Restart `backend`. The training screen will show the limit with medgift/quantimage2-frontend#44.

### 3.5.0

- **Analysis setups (#61)** — New entity `AnalysisSetup` (table `analysis_setup`): one outcome (label category) plus one data split on one extraction, per user, frozen by an explicit **Lock**. Feature collections and models now belong to a setup (`setup_id` on `feature_collection` and `model`), so models trained on different splits or labels are no longer compared side by side (in prod, 21% of the collections with models held models trained on 2–8 different splits). New blueprint `routes/analysis_setups.py`:
  - `GET /analysis-setups/album/<album_id>`, `GET|POST /analysis-setups/extraction/<extraction_id>`, `GET|PATCH|DELETE /analysis-setups/<id>`, `POST /analysis-setups/<id>/lock`, `POST /analysis-setups/<id>/copy` (to the same or another extraction of the album; `include_collections` copies collections with the feature IDs that exist in the target).
  - A draft's name, outcome and split are editable; once locked only the name. **Lock** removes patients without a complete label (`Outcome`, or `Time` + `Event`, not empty/`Undefined`) from the lists and reports how many (`removed_unlabelled_patients`); a full-dataset setup locks on every labelled patient of the extraction. Locking also locks the outcome's labels (`label_category.locked_at`): saving labels or deleting the outcome then returns 409 (renaming stays allowed). Deleting a setup deletes its collections, models and model files, and unlocks the outcome when no other locked setup uses it; with `?delete_outcome=true` it also deletes the outcome and its labels when no other setup or model uses it (the response then includes `deleted.outcome`: true/false).
  - `POST /feature-collections/new` requires `setupID` of a locked setup (the split comes from the setup); new `POST /feature-collections/<id>/copy`; `PATCH` accepts only `name`, `feature_ids`; listing takes `?setup_id=`.
  - **Training** (`POST /models/<album_id>`) requires `setup-id` of a locked setup: outcome, split, patients **and labels are read from the DB**, never from the request body. `training-id` is now `train_{extraction}_s{setup}[_{collection}]`. Model JSON gains `setup_id`, `label_category_id`.
  - **Compare / compare-data / ROC / prediction plots**: 404 for models of another user, 400 when the models belong to different setups; `compare-data` returns `warnings.different_split_model_ids` (legacy setups with mixed splits).
  - Feature-details, the extraction summary and FDR accept an optional `setup_id` (the setup's outcome, split and DB labels); without it they behave as before.
  - Ownership checks (404) added to the label routes and to collection get/patch/delete.
  - `PATCH /analysis-setups/<id>` clearing both `training_patients` and `test_patients` (null) resets `train_test_split_type` to `automatic` unless the request sets it. `DELETE /labels/<id>` on an outcome used by setups returns 409 naming them.
- **Timestamps in UTC** — All `created_at` / `updated_at` / `locked_at` values in API responses now carry an explicit offset (`2026-11-30T15:24:05+00:00`). They were naive UTC, so browsers showed them in local time one or two hours early.
- **Breaking API change** — Training and collection creation require a setup: deploy together with **frontend 3.5** (medgift/quantimage2-frontend#42).
- **Deploy notes** — Image tags bumped to 3.5.0. **Database migration required**, with the script below (not alembic: revision files are per machine). Order matters: the new backend fails on collections/models until the new columns exist.
  1. Back up the DB (`mysqldump`).
  2. Stop the stack, pull/build the 3.5.0 images, and **before** starting the backend run `docker compose run --rm backend python -m scripts.migrate_analysis_setups --schema-only` (adds the `analysis_setup` table and the three nullable columns).
  3. `... python -m scripts.migrate_analysis_setups --dry-run` and check the counts. Existing data is sorted into one locked **legacy** setup per (extraction, outcome) that has models (`mixed_splits` when its models used several splits; its split = the most recent model's), collections whose models span several outcomes are copied into each other outcome's setup, and collections without models (and models without outcome) go to one **Unassigned** setup per extraction. Expected on prod: 0 models left without a setup, about 3 collection copies, 57 collections Unassigned.
  4. `... python -m scripts.migrate_analysis_setups` (idempotent: a second run reports all zeros). Then start the stack.
  - On other dev machines, run the same script once (their `alembic upgrade head` won't create these columns).
  - `scripts/prepare_class_users.py` now creates a locked setup per class user (only when the outcome check passes) and unlocks outcomes it no longer uses; the old split columns are still written for one release.
  - **Rollback**: the 3.4.3 images run on the migrated DB (they ignore the new table and columns); restore the backup for a full rollback.

### 3.4.3

- **MR submodalities merged into a single "MR" modality** — With `submodalities: true`, each MR series whose SeriesDescription contains ` --- <name>` must be stored as its own modality (`MR_T2MAP`, `MR_ADC`, …). The legacy okapy put the submodality into its `modality` column. The new okapy (`refactor/major-restructure`, used since 3.4) keeps `modality` as the bare DICOM modality (`MR`) and puts the submodality in `modality_key`. `store_features` still read `modality`, so every MR series of a patient was stored as one `MR` modality, and the feature values of the different submodalities overwrote each other. `store_features` now stores `modality_key`, falling back to `modality` when it is missing. **Extractions run with submodalities since the okapy switch have mixed MR features: re-extract them.** Extractions without submodalities, and those run before the switch, are unaffected.
- **Deploy notes** — Image tags bumped to 3.4.3. No database migration. Restart `celery_extraction` (the shared package changed).

### 3.4.2

- **IPCRidge scored with an inverted c-index (#57)** — `IPCRidge` predicts (log) survival time, where higher means longer survival, but the c-index treated every prediction as a risk score, so IPCRidge scored about 1 − its real c-index (≈0.3 instead of ≈0.7) and practically never won the survival grid search. When it did win, its test c-index, bootstrap values and feature importances were inverted. The grid-search scorer (`CIndexScorer`), the test-set bootstrap and the permutation feature importance now negate the predictions of estimators that sksurv marks as predicting time (`_predict_risk_score = False`), like sksurv's own `score()`. Per-patient risk scores shown to users were already correct and are unchanged. **Models already trained** with IPCRidge in their grid keep their stored metrics; retrain them if needed.
- **No silent zero test metrics** — `calculate_scores` raises a `TypeError` for a scorer without `_score_func` instead of saving 0 as the metric.
- **Deploy notes** — Image tags bumped to 3.4.2. No database migration. Restart `backend` and `celery_training` (the shared package changed).

### 3.4.1

- **Trainings no longer run twice (#54)** — A training that ran longer than Redis's 1 h visibility timeout was redelivered every hour and the copies ran in parallel (in production, 3 trainings became 39 runs). The `train` task now sets `acks_late=False`, so its message is acknowledged when it starts. **Behavior change:** a training lost in a worker crash is no longer retried; resubmit it. The broker gets `visibility_timeout = 43200` s (12 h: above the hard limit of every `acks_late` task and of `train`, since a training reserved by a busy worker stays unacknowledged until a slot frees; the result backend options are unchanged), `worker_prefetch_multiplier = 1`, and the two extraction finalize callbacks get a 600 s hard limit.
- **Flower no longer re-queues tasks** — Every broker consumer restores unacknowledged messages with its own visibility timeout, and Flower (event receiver, `inspect` calls from its UI/API) used the Redis default of 1 h, so long extractions and queued trainings could run twice whatever the workers were set to. Flower now starts from `flower/flower_app.py` (`celery --app=flower_app flower`), which uses the same 12 h timeout.
- **Training time limits** — New env vars `TRAINING_SOFT_TIME_LIMIT` (default `21600`) and `TRAINING_TIME_LIMIT` (default soft + `600`). Reaching the soft limit is reported as a failed training on `training-status`; no model is saved. This also holds when the grid search runs in-process (`n_jobs` 1), where `GridSearchCV` used to swallow the limit as a failed fit. Keep soft < hard < 43200 s (the broker visibility timeout), or queued trainings can be redelivered again.
- **No more CPU oversubscription** — `GRID_SEARCH_CONCURRENCY=-1` now means "auto": the training worker's available cores divided by its `CELERY_WORKER_CONCURRENCY` (minimum 1). A positive value is an explicit per-training override. The resolved value is used by `GridSearchCV` and by the test-set permutation feature importance, which used to run on one core. Default training worker concurrency lowered from 8 to 2 (`env_files/workers-training.env`), so each training gets half the cores (20 on a 40-core server) and further trainings wait in the queue. For teaching sessions with many simultaneous trainings, raise it (e.g. `10` → 4 cores each, all start at once) and restart the training worker; total throughput stays about the same.
- **Clear survival test-set errors** — A survival training whose test set has no events (all test patients censored) now fails before the grid search with a plain message suggesting a larger test set or another split, instead of a sksurv traceback (`All samples are censored`) after hours of training. Too few events for the bootstrap (an all-censored resample, or no comparable pairs for the c-index) and NaN test metrics are reported the same way. These user-fixable errors (`TrainingDataError`) are shown without a traceback; other failures still include it. A training rejected for NaN test metrics no longer leaves a model file on disk.
- **Lighter progress reporting** — The grid-search progress scorer no longer builds a Flask app and a new Socket.IO client on every scoring call; it reuses one client per process.
- **Deploy notes** — Image tags bumped to 3.4.1; **rebuild the Flower image** (`docker compose build flower`). No database migration. Before deploying: check that the production `.env` doesn't override `CELERY_WORKER_CONCURRENCY` / `GRID_SEARCH_CONCURRENCY` with the old values. Before restarting the training worker, look in the Celery Redis (`redis`, not `redis-socket`) for leftover copies of old trainings, in the `unacked` hash and the `training` queue, and purge them if any are found.

### 3.4

- **Univariate feature screening with FDR control** — New endpoint `POST /fdr/simpleFDR` (`routes/FDR.py`, `service/FDR.py`) screens the selected radiomics + clinical features of an extraction or collection one by one against the outcome and applies Benjamini–Hochberg multiple-testing correction (`statsmodels`). The test is chosen from the feature's measurement scale and the outcome type: Mann-Whitney U / Kruskal-Wallis (continuous, classification), chi-square or Fisher exact (categorical, classification), Wald test on a univariate Cox model (continuous, survival) and k-sample log-rank (categorical, survival). The response lists, for each requested q-value, the surviving features with raw and adjusted p-values, the test used and its statistic. Features that cannot be tested (constant, too few observations/events, non-converging Cox fit) are skipped instead of voiding the whole correction. Screening tests exactly the features sent: clinical features are the `<file_id>::<name>` copies selected, and radiomics values come from the collection when it holds every selected feature, otherwise from the extraction, so features ticked outside a saved collection can be screened too. Covered by `tests/test_fdr.py`. New backend deps: `statsmodels`, `scipy`.
- **Extraction overview summary** — New read-only endpoint `GET /extractions/<id>/summary` (`routes/features.py`, `service/extraction_summary.py`) for the Overview tab. It returns: the extraction config parsed from its stored YAML, one row per extracted modality, with resampling spacing and interpolation, normalization, pyradiomics settings (bin width/count, …), image types and feature classes, plus padding and general flags; feature counts by family and image filter; and dataset counts (studies, split type, train/test sizes). Settings are resolved the way okapy applies them: the modality key, then its prefix (`MR_T1Pre` → `MR`), then `default`, merged over `common`; `feature_extraction.common` extractors apply to every modality. Owner-only (404 for another user's extraction). Only reads config files under the owner's config directory (resolved path, symlinks followed). Never returns patient IDs or file paths, and never calls Kheops or Celery. Configs that are missing, unparseable, or in an unrecognised format (e.g. deep-features configs) return `config.status` `missing` / `invalid` / `unrecognized` instead of failing. Padding is reported without a unit: okapy reads it as voxels now, but as millimetres before its update, and the stored YAML doesn't say which. Covered by `tests/test_extraction_summary.py` and `tests/test_extraction_summary_audit.py`.
- **Okapy / PyRadiomics extraction stack** — Workers now build against the Okapy `refactor/major-restructure` branch (new `load_config` / `build_extraction_pipeline` API, per-task extraction workspace). PyRadiomics is pinned to the `v3.1.0` tag and numpy is held at 1.x through `workers/requirements-constraints.txt` (`master` needs numpy 2 and returned complex-valued features, causing `Data truncated for column 'value'` on insert). Extraction workspaces live on the shared data volume (`QUANTIMAGE_WORK_DIR=/quantimage2-data/tmp/extraction`) instead of the container's writable layer.
- **Extraction cancellation fixes** — Cancelling an extraction now revokes the queued tasks too (task IDs are recorded when the chord is dispatched, revoked in one broadcast) and the unused chord group result is dropped. Worker tasks clean up the downloaded study in a `finally` block, a revoke raises `SoftTimeLimitExceeded` so cleanup still runs, and a cancellation is no longer reported as a failed extraction (a real soft time limit still is). Study downloads are streamed to disk in chunks instead of read into memory.
- **Robustness fixes**:
  - `get_or_create()` no longer takes the `FOR UPDATE` row lock when the row already exists, which serialised every feature-page load of an album on one lock and caused `1205` lock-wait timeouts.
  - Kheops and Flower HTTP calls have connect/read timeouts (`KHEOPS_HTTP_TIMEOUT`), so a hung PACS connection releases its request or worker slot.
  - Failed feature-task status is JSON-serialisable (raw exception objects are stringified) and reports the correct exception type for multi-line messages.
  - Clinical-data uploads are filtered to the album's patients and a file with no matching patient returns a JSON 400 instead of an HTML error page; training and dedup skip value-less orphan definitions that used to crash `set_index("PatientID")`.
- **Default presets** — `mask_preprocessing` removed from all default presets and the PET/CT volume resampler order lowered from 3 to 1.
- **Docker / env** — Dev `keycloak` and `keycloak-db` restart automatically; the solo-pool debug command in `docker-compose.override.yml` is commented out by default (it cannot terminate a running task, so cancellation behaves differently than with the production prefork pool); dead `CELERY_WORKER_CONCURRENCY` interpolation removed from `workers.env` (per-worker values live in `workers-extraction.env` / `workers-training.env`). Image tags bumped to 3.4. No database migration is required for this release.

### 3.3

- **Multi-file clinical features** — Clinical feature definitions are now scoped to an uploaded CSV file (new `ClinicalFeatureFile` model + `clinical_feature_file_id` foreign key on definitions), so several clinical-data files can coexist per album. New REST endpoints: `GET/POST /clinical-features-files` and `PATCH/DELETE /clinical-features-files/<id>` to list, upload, rename and delete files.
- **Clinical features correctness & security fixes**:
  - Re-uploading a clinical-data file now **replaces** its values per file instead of appending, so duplicate `(patient, definition)` value rows are no longer created.
  - Legacy `FeatureCollection`s referencing clinical feature IDs resolve to a single definition (lowest file id / "Legacy" file), so old collections don't pull the same feature from multiple files.
  - `PATCH /clinical-features-definitions` enforces ownership (prevents IDOR via client-supplied ids) and returns 400/404 on malformed bodies instead of 500.
  - `/clinical-features/unique-values` skips columns with no matching definition instead of failing with a 500.
  - Added regression tests (`tests/test_clinical_features_routes.py`), including an `ON DELETE CASCADE` test.
- **Dropped MATLAB/ZRAD build** — Removed the dead MATLAB/MCR environment and ZRAD build steps from `workers/Dockerfile` and deleted `docker-compose.zrad.yml`. The `zrad`/`tex` feature-ID prefixes are kept for **parsing only** (see [Radiomics feature prefixes](#radiomics-feature-prefixes-legacy-zrad--riesz)).
- **Docker Compose improvements** — Services restart automatically (`restart: unless-stopped`) and `depends_on` uses the MySQL healthcheck so backend/workers wait for the database to be ready.
- **Migration workflow change** — On startup the dev/local entrypoint only **applies** migrations (`alembic upgrade head`); it no longer auto-generates them (see [Database migrations](#database-migrations)). ⚠️ Upgrading to 3.3 requires applying the `clinical_feature_file` migration to existing databases — migration files are git-ignored, so it must be present on (or recreated on) the target machine. On the HEVS production server this was done with the hand-written backfill in [`docs/fix_clinical_feature_file_id_backfill.sql`](docs/fix_clinical_feature_file_id_backfill.sql) (creates one `clinical_feature_file` per existing `(user_id, album_id)` group, links existing definitions, then enforces the `NOT NULL` FK). Apply the same script to any other database still on the pre-3.3 schema.

### 3.2

- **Upgraded to Python 3.12** — Updated base Docker images, dependencies, and fixed compatibility issues with SQLAlchemy 2.0, Pandas 2.x, and Python 3.12 runtime changes.
- **Added unit tests** — Introduced a `tests/` suite covering shared utilities, ORM models, ML pipeline, REST API routes, Celery worker functions, and feature storage.

### 3.1

- Previous stable release (Python 3.8).

## Context

This repository is part of the QuantImage v2 platform, which includes the following repositories:

- https://github.com/medgift/quantimage2-setup - Setup script for the platform
- https://github.com/medgift/quantimage2-frontend - Frontend in React
- https://github.com/medgift/quantimage2_backend - Backend in Python
- https://github.com/medgift/quantimage2-kheops - Custom configuration for the [Kheops](https://kheops.online) platform

## Deployment on ehealth server at HEVS
When deploying this project on the ehealth server one needs to ensure that another instance of keycloak has not been started by another project. This repo is supposed
to only start keycloak if another one is already running. If this process does not work and you end up with two instances of keycloak running we end up with authentification problems.

After starting quantimage - please check:

 `docker ps | grep keycloak`. If you find two - then grab the id of the container named quantimagev2-keycloak and finally remove the running keycloak container and associated postgres database container by doing `docker rm -f <id_container>`. Possibly `docker compose rm <docker_compose_service_name> is working as well.

## Project Structure

### Docker

The project uses Docker for easy build & deployment, using the following files :

- `webapp/Dockerfile` : Installs the Python backend dependencies and starts the Flask server
- `workers/Dockerfile` : Installs the Celery worker dependencies and starts the worker
- `flower/Dockerfile` : Installs & starts the Flower monitoring interface for the Celery workers
- `docker-compose.yml` : Base Docker Compose file
- `docker-compose.override.yml` : Override file for local development, exposing ports & mapping source directories to containers.
- `docker-compose.local.yml` : Exports ports but does not map the source code directly
- `docker-compose.vm.yml` : File for the [QuantImage v2 VM](https://medgift.github.io/quantimage-v2-info/#getting-started), restarting containers automatically on reboot or crash
- `docker-compose.prod.yml` : Production file for use with Traefik

Below is an overview of the various containers that constitute the backend:

![Docker Containers Overview](docs/source/_static/backend-structure.png)

### Local development
The .env file defines the QUANTIMAGE2_DATA_MOUNT_DIRECTORY environment variable to specify which directory will be used
to mount the different docker volumes. This is not part of git - please set the mounting directory at setup and create a `.env` file at the root of this repo when setting up the repo for the first time.

The content of the file could be the following:

```
# Docker volumes mount directory
QUANTIMAGE2_DATA_MOUNT_DIRECTORY=/Users/thomasvetterli/quantimage2-data
```

*Note:* On macOS you cannot mount on / as it's not writeable on the newest versions of macOS.

To run the python code locally without being in the web app use the following steps:
- install homebrew and pyenv to install python version
- install python 3.8 `pyenv install 3.8.15` (it's what is used in the webapp dockerfile and workers dockerfile)
- install [`uv`](https://github.com/astral-sh/uv) to manage python virtual environments plus install requirements
- create a virutal environment in the sub folder that you want to work on: `uv venv` (you may need one for the webapp and one for the worker)
- install dependencies with `uv pip install -r requirements.txt`
- for jupyter notebook development - run (after having activated the environment with `ßource .venv/bin/activate`) - `python -m ipykernel install --user --name webapp --display-name "Webapp python environment"`
- in the notebook subfolder we provide example scrips on how to interact with the db via pandas or a local flask context.

### Database migrations

Schema changes are managed with [Alembic](https://alembic.sqlalchemy.org/). **Important:** the
migration files under `webapp/alembic/versions/` are **git-ignored**, and the dev container only
**applies** migrations on startup — it no longer auto-generates them.

What this means in practice:

- **On container start (dev/local only):** when `DB_AUTOMIGRATE=1` (set in `env_files/debug.env`
  / `docker-compose.local.yml`), the entrypoint runs `alembic upgrade head` to apply any pending
  migrations. It does **not** create migrations — that previously produced an empty revision file
  on every boot.
- **When you change a model** (`shared/quantimage2_backend_common/models.py`) you must generate the
  migration yourself and apply it:
  ```bash
  docker compose exec backend alembic revision --autogenerate -m "describe change"
  # review the generated file. Autogenerate only emits schema DDL (CREATE TABLE / ADD COLUMN);
  # if existing rows need values for a new NOT NULL column, add the data backfill SQL by hand.
  docker compose exec backend alembic upgrade head
  ```
- **Migrations do not reach other machines or prod via git** (they are ignored). A migration that
  must be shared — especially one with a hand-written data backfill — has to be **force-added**
  (`git add -f webapp/alembic/versions/<file>.py`) or applied to the target database manually.
- **Production** does not set `DB_AUTOMIGRATE`, so it never runs Alembic automatically. After a
  deploy that includes a schema change, apply it manually (take a DB backup first):
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.prod.yml exec backend alembic upgrade head
  ```
  This requires the migration file to be present on the prod server (see the git-ignore note above).
- **Worked example (3.3 `clinical_feature_file`):** because the migration file never reached the
  HEVS prod server, the new code ran against the old schema and every `ClinicalFeatureDefinition`
  query failed with `Unknown column 'clinical_feature_definition.clinical_feature_file_id'`. The new
  `clinical_feature_file` table had been auto-created (SQLAlchemy creates missing tables but never
  alters existing ones), but the `NOT NULL` FK column was never added to the pre-existing
  `clinical_feature_definition` table. The fix — applied directly as SQL since no migration file was
  available — is checked in at
  [`docs/fix_clinical_feature_file_id_backfill.sql`](docs/fix_clinical_feature_file_id_backfill.sql):
  add the column nullable, create one `clinical_feature_file` per existing `(user_id, album_id)`
  group, backfill the FK on every definition, then switch the column to `NOT NULL` + add the FK.
  Take a DB backup first (`mysqldump`), then run it as root:
  ```bash
  docker compose exec -T db mysqldump -u root -p quantimage2 > backup_before_cff_fix.sql
  docker compose exec -T db mysql -u root -p quantimage2 < docs/fix_clinical_feature_file_id_backfill.sql
  ```

### Radiomics feature prefixes (legacy ZRAD / Riesz)

Radiomics feature IDs are `{modality}‑{roi}‑{feature_name}` (the separator is U+2011, a
non-breaking hyphen) and the `{feature_name}` must start with a known prefix listed in
`shared/quantimage2_backend_common/const.py` (`prefixes`, used by `featureIDMatcher`).

`ZRAD_FEATURE_PREFIXES = ["zrad"]` and `RIESZ_FEATURE_PREFIXES = ["tex"]` are kept **for
parsing only**. We no longer compute ZRAD or Riesz features (the ZRAD build/extraction
support was removed), but these prefixes must stay so that feature IDs already stored in the
database continue to parse. Removing a prefix makes `featureIDMatcher` silently drop or
misclassify existing rows with that prefix — do not remove them without first confirming no
such features exist in the database and updating the frontend + a data migration accordingly.

### Code Structure

See the [Documentation](https://quantimage-v2-backend.readthedocs.io/en/latest/) for more information on the code structure.

