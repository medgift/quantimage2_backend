import os
import sys
from typing import List
import json

import pandas
import pandas as pd
from pandas.core.frame import DataFrame
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, OrdinalEncoder
from mlxtend.evaluate import permutation_test as permutation_test_mlxtend
from modeling.classification import Classification
from modeling.survival import Survival
from modeling.utils import get_random_seed
from quantimage2_backend_common.const import (
    FEATURE_ID_SEPARATOR,
    CLINICAL_FEATURE_ID_SEPARATOR,
    MODEL_TYPES,
    ESTIMATOR_STEP,
)
from quantimage2_backend_common.models import (
    FeatureCollection,
    FeatureExtraction,
    ClinicalFeatureDefinition,
    ClinicalFeatureValue,
    ClinicalFeatureEncodings,
    ClinicalFeatureTypes,
    ClinicalFeatureMissingValues,
    Model,
)
from quantimage2_backend_common.utils import get_training_id
from service.clinical_features_dedup import (
    dedupe_definitions_by_name,
    definition_ids_with_values,
)
from service.feature_transformation import (
    OUTCOME_FIELD_CLASSIFICATION,
    OUTCOME_FIELD_SURVIVAL_EVENT,
    OUTCOME_FIELD_SURVIVAL_TIME,
    transform_studies_collection_features_to_df,
    transform_studies_features_to_df,
)


def get_features_labels(
    extraction_id,
    collection_id,
    studies,
    gt,
    outcome_columns=[OUTCOME_FIELD_CLASSIFICATION],
    impute=True,
):
    extraction = FeatureExtraction.find_by_id(extraction_id)

    if collection_id:
        collection = FeatureCollection.find_by_id(collection_id)
        header, features_df = transform_studies_collection_features_to_df(
            collection, studies
        )
    else:
        header, features_df = transform_studies_features_to_df(extraction, studies)

    # Get Labels DataFrame
    # TODO - Allow choosing a mode (Patient only or Patient + ROI)
    labels_df = pandas.DataFrame(gt, columns=["PatientID", *outcome_columns])

    labels_df_indexed = labels_df.set_index("PatientID", drop=True)

    # TODO - Check how to best deal with this, so far we ignore unlabelled patients
    label_conditions = None
    for column in outcome_columns:
        if label_conditions is None:
            label_conditions = (labels_df[column] != "") & (labels_df[column].notnull())
        else:
            label_conditions = (
                label_conditions
                & (labels_df[column] != "")
                & (labels_df[column].notnull())
            )

    labelled_patients = list(labels_df[label_conditions]["PatientID"])

    # Filter out unlabelled patients
    features_df = features_df[features_df.PatientID.isin(labelled_patients)]
    labels_df_indexed = labels_df_indexed.filter(items=labelled_patients, axis=0)

    # Concatenate features by modality & ROI
    features_df = concatenate_modalities_rois(features_df)

    # Sort both dataframe by index to ensure same order
    labels_df_indexed.sort_index(inplace=True)
    features_df.sort_index(inplace=True)

    # TODO - This will be done in Melampus also in the future
    # Impute mean for NaNs
    if impute:
        features_df = features_df.fillna(features_df.mean(numeric_only=True))

    return features_df, labels_df_indexed


def concatenate_modalities_rois(features_df):
    # Concatenate features from the various modalities & ROIs (if necessary)

    # Keep PatientID
    patient_id_df = features_df["PatientID"].to_frame()
    unique_pid_df = patient_id_df.drop_duplicates(subset="PatientID")
    unique_pid_df = unique_pid_df.set_index("PatientID", drop=False)

    separator = FEATURE_ID_SEPARATOR

    to_concat = [unique_pid_df]
    # Groupe dataframes by Modality & ROI
    for group, groupDf in features_df.groupby(["Modality", "ROI"]):
        # Only keep selected modalities & ROIs
        without_modality_and_roi_df = groupDf.drop(["Modality", "ROI"], axis=1)
        without_modality_and_roi_df = without_modality_and_roi_df.set_index(
            "PatientID", drop=True
        )
        prefix = separator.join(group)
        without_modality_and_roi_df = without_modality_and_roi_df.add_prefix(
            prefix + separator
        )
        # Drop columns with only NaNs
        without_modality_and_roi_df.dropna(axis=1, inplace=True, how="all")
        to_concat.append(without_modality_and_roi_df)

    # Add back the Patient ID at the end
    concatenated_df = pandas.concat(to_concat, axis=1)

    return concatenated_df


def train_model(
    extraction_id,
    collection_id,
    album,
    studies,
    feature_selection,
    label_category,
    data_splitting_type,
    train_test_splitting_type,
    training_patients,
    test_patients,
    gt,
    user_id,
    setup_id=None,
):

    if MODEL_TYPES(label_category.label_type) == MODEL_TYPES.CLASSIFICATION:
        outcome_columns = [OUTCOME_FIELD_CLASSIFICATION]
        ModelClass = Classification
        estimator_step = ESTIMATOR_STEP.CLASSIFICATION.value
        refit_metric = "auc"
    elif MODEL_TYPES(label_category.label_type) == MODEL_TYPES.SURVIVAL:
        outcome_columns = [OUTCOME_FIELD_SURVIVAL_TIME, OUTCOME_FIELD_SURVIVAL_EVENT]
        ModelClass = Survival
        estimator_step = ESTIMATOR_STEP.SURVIVAL.value
        refit_metric = "c-index"
    else:
        raise NotImplementedError()

    features_df, labels_df_indexed = get_features_labels(
        extraction_id,
        collection_id,
        studies,
        gt,
        outcome_columns=outcome_columns,
    )

    # Convert to numeric values
    labels_df_indexed = labels_df_indexed.apply(pandas.to_numeric)

    # clinical features - we use the training_patients + test_patients concatenation to keep track of all patients
    # in the system - this may lead to features becoming null values if the train and test patients have more patients
    # than the clinical features
    all_patients = (
        training_patients + test_patients if test_patients else training_patients
    )

    clinical_features = get_clinical_features(
        user_id, collection_id, all_patients, album
    )

    if len(clinical_features) > 0 and len(features_df) > 0:
        features_df = pandas.merge(
            features_df,
            clinical_features,
            left_index=True,
            right_index=True,
            how="left",
        )
    elif len(features_df) > 0:
        features_df = features_df
    elif len(clinical_features) > 0:
        features_df = clinical_features
        features_df["PatientID"] = features_df.index
    else:
        raise ValueError("Neither clinical nore imaging features where selected")

    # Convert to numeric values
    labels_df_indexed = labels_df_indexed.apply(pandas.to_numeric)

    random_seed = get_random_seed()

    training_id = get_training_id(extraction_id, collection_id, setup_id=setup_id)

    model = ModelClass(
        feature_extraction_id=extraction_id,
        collection_id=collection_id,
        album=album,
        feature_selection=feature_selection,
        feature_names=features_df.columns,  # TODO - This might change with feature selection
        estimator_step=estimator_step,
        label_category=label_category,
        features_df=features_df,
        labels_df=labels_df_indexed,
        data_splitting_type=data_splitting_type,
        train_test_splitting_type=train_test_splitting_type,
        training_patients=training_patients,
        test_patients=test_patients,
        random_seed=random_seed,
        refit_metric=refit_metric,
        n_jobs=int(os.environ["GRID_SEARCH_CONCURRENCY"]),
        training_id=training_id,
        setup_id=setup_id,
    )

    return model.create_model()


def resolve_collection_clinical_definitions(
    feature_ids: List[str],
    full_clin_feature_definitions: List[ClinicalFeatureDefinition],
    ids_with_values: set = None,
) -> List[ClinicalFeatureDefinition]:
    """Map a feature collection's clinical feature_ids to definition rows.

    A clinical feature ID is anything in ``feature_ids`` that does not contain
    the radiomics U+2011 separator. Two formats are accepted:
      - "<file_id>::<name>" (post multi-CSV change)
      - "<name>"            (legacy collections from before multi-CSV)

    Returns a list of matched ClinicalFeatureDefinition rows, deduplicated by
    id so the same feature is never pulled in twice.
    """
    exact_pairs = set()  # {(file_id, name)} from the namespaced format
    legacy_names = set()  # {name} from the bare format (file unspecified)
    for feature_id in feature_ids:
        if FEATURE_ID_SEPARATOR in feature_id:
            continue  # radiomics ID, skip
        if CLINICAL_FEATURE_ID_SEPARATOR in feature_id:
            fpart, nm = feature_id.split(CLINICAL_FEATURE_ID_SEPARATOR, 1)
            try:
                exact_pairs.add((int(fpart), nm))
            except ValueError:
                legacy_names.add(feature_id)
        else:
            legacy_names.add(feature_id)

    selected = {}
    for d in full_clin_feature_definitions:
        if (d.clinical_feature_file_id, d.name) in exact_pairs:
            selected[d.id] = d

    # A legacy bare name can now match definitions in several files. Resolve the
    # ambiguity deterministically to a single column: the definition in the
    # lowest file_id, which is the migration-backfilled "Legacy" file (created
    # before any later uploads) — i.e. the original the collection referred to.
    # This avoids silently doubling the feature set.
    for name in legacy_names:
        candidates = [d for d in full_clin_feature_definitions if d.name == name]
        if candidates:
            chosen = min(candidates, key=lambda d: d.clinical_feature_file_id)
            selected[chosen.id] = chosen

    # Even if the collection explicitly selected the same name from several
    # files (e.g. "1::CenterID" and "2::CenterID"), the feature must only enter
    # the model once: keep the newest file's copy (that actually has values).
    clin_feature_definitions = dedupe_definitions_by_name(
        selected.values(), ids_with_values
    )

    if (exact_pairs or legacy_names) and not clin_feature_definitions:
        raise ValueError(
            f"Assumed that the feature collection contained these clinical features "
            f"{sorted(exact_pairs)} / {sorted(legacy_names)} but none were matched. "
            f"Definitions present: {[(d.clinical_feature_file_id, d.name) for d in full_clin_feature_definitions]}"
        )

    return clin_feature_definitions


def _resolve_definitions(full_clin_feature_definitions, collection_id):
    """Narrow an album's clinical definitions to the ones to actually use."""
    # Which definitions actually have data: a failed/partial upload can leave a
    # newer definition with no values, and that empty definition must neither
    # shadow an older file's data (dedup) nor crash the callers' build loops.
    ids_with_values = definition_ids_with_values(
        [d.id for d in full_clin_feature_definitions]
    )

    if collection_id:
        feature_collection = FeatureCollection.find_by_id(collection_id)
        return resolve_collection_clinical_definitions(
            feature_collection.feature_ids,
            full_clin_feature_definitions,
            ids_with_values,
        )

    # If collection_id is None we use all clinical features. A name present in
    # several uploaded files must only be used once: keep the newest file's
    # copy (see service.clinical_features_dedup).
    return dedupe_definitions_by_name(full_clin_feature_definitions, ids_with_values)


def resolve_clinical_definitions(user_id: str, collection_id, album) -> List:
    """Clinical definitions to use for an album, one per feature name.

    Applies the same rule as the training matrix below. The univariate
    screening in ``service.FDR`` does not use it: screening tests exactly the
    clinical copies the user selected, which can differ from a saved
    collection. Requires an app context (it queries the DB).
    """
    return _resolve_definitions(
        ClinicalFeatureDefinition.find_by_user_id_and_album_id(
            user_id, album["album_id"]
        ),
        collection_id,
    )


def get_clinical_features(
    user_id: str, collection_id: str, radiomics_patient_ids: List[str], album: str
):
    full_clin_feature_definitions = (
        ClinicalFeatureDefinition.find_by_user_id_and_album_id(
            user_id, album["album_id"]
        )
    )

    clin_feature_definitions = _resolve_definitions(
        full_clin_feature_definitions, collection_id
    )

    if len(clin_feature_definitions) == 0:
        return pandas.DataFrame()

    all_features = []

    # Here we could implement the logic to transform the clinical features [one hot encoding, normalization etc..
    print("Number of clin feature definitions", len(clin_feature_definitions))
    print("names of clin feat def", [i.name for i in clin_feature_definitions])
    print(user_id)
    for clin_feature in clin_feature_definitions:
        # Namespace the column by file_id so the same column name in two
        # uploaded CSVs lands in two distinct columns in the merged matrix.
        col_name = f"{clin_feature.clinical_feature_file_id}{CLINICAL_FEATURE_ID_SEPARATOR}{clin_feature.name}"

        clin_feature_values = (
            ClinicalFeatureValue.find_by_clinical_feature_definition_ids(
                [clin_feature.id]
            )
        )
        if not clin_feature_values:
            # A definition can exist with no stored values — e.g. an upload whose
            # patients didn't match the album leaves the file's definitions but
            # saves no values. Building a frame from an empty list and calling
            # set_index("PatientID") raises "None of ['PatientID'] are in the
            # columns" and crashes training. Such a definition carries no data,
            # so skip it.
            continue
        clin_feature_df = pandas.DataFrame.from_dict(
            [i.to_dict() for i in clin_feature_values]
        )
        clin_feature_df.rename(
            columns={"value": col_name, "patient_id": "PatientID"},
            inplace=True,
        )
        clin_feature_df.set_index("PatientID", inplace=True)
        radiomics_patient_ids_df = pd.DataFrame(index=radiomics_patient_ids)
        clin_feature_df = pd.merge(
            clin_feature_df,
            radiomics_patient_ids_df,
            left_index=True,
            right_index=True,
            how="outer",
        )

        index = clin_feature_df.index
        clin_feature_df.drop(columns=["clinical_feature_definition_id"], inplace=True)

        clin_feature_encoding = ClinicalFeatureEncodings(clin_feature.encoding)
        clin_feature_type = ClinicalFeatureTypes(clin_feature.feat_type)
        clin_missing_values = ClinicalFeatureMissingValues(clin_feature.missing_values)

        missing_values_idx = (
            clin_feature_df[col_name].apply(lambda x: x is None)
            | clin_feature_df[col_name].isnull()
            | clin_feature_df[col_name].apply(
                lambda x: str(x).lower() in ["n/a", "n(a"]
            )
        )

        non_missing_values = clin_feature_df.loc[~missing_values_idx][col_name]
        if (
            missing_values_idx.sum() > 0
        ):  # only apply missing values logic if there are actually missing values
            print("missing values for", col_name, clin_missing_values)
            if clin_missing_values != ClinicalFeatureMissingValues.DROP:
                if clin_missing_values == ClinicalFeatureMissingValues.NONE:
                    pass
                elif clin_missing_values == ClinicalFeatureMissingValues.MEDIAN:
                    try:
                        value = non_missing_values.astype(float).median()
                    except:
                        raise ValueError(
                            f"Tried to compute the median of {col_name} but failed"
                        )

                elif clin_missing_values == ClinicalFeatureMissingValues.MEAN:
                    try:
                        value = non_missing_values.astype(float).mean()
                    except:
                        raise ValueError(
                            f"Tried to compute the mean of {col_name} but failed"
                        )
                elif clin_missing_values == ClinicalFeatureMissingValues.MODE:
                    try:
                        value = non_missing_values.mode().values[0]
                    except:
                        raise ValueError(
                            f"Tried to compute the mode of {col_name} but failed"
                        )

                clin_feature_df.loc[missing_values_idx, col_name] = value

            else:  # If we drop the missing values we need to get rid of them before the encoding.
                clin_feature_df = clin_feature_df.loc[~missing_values_idx]

        if clin_feature_type == ClinicalFeatureTypes.CATEGORICAL:
            if clin_feature_encoding == ClinicalFeatureEncodings.ONE_HOT_ENCODING:
                enc = OneHotEncoder(handle_unknown="ignore")
                enc.fit(clin_feature_df[[col_name]])
                transformed = enc.transform(clin_feature_df[[col_name]]).toarray()
                clin_feature_df = pandas.DataFrame(
                    data=transformed,
                    index=index,
                    columns=enc.get_feature_names_out([col_name]),
                )
            elif clin_feature_encoding == ClinicalFeatureEncodings.ORDERED_CATEGORIES:
                ordered_categories_encoder = OrdinalEncoder()
                ordered_categories_encoder.fit(clin_feature_df[[col_name]])
                ordered_categories_order = "_".join(
                    ordered_categories_encoder.categories_[0]
                )

                transformed = ordered_categories_encoder.transform(
                    clin_feature_df[[col_name]]
                )
                clin_feature_df = pandas.DataFrame(
                    data=transformed,
                    index=index,
                    columns=[f"{col_name}_{ordered_categories_order}"],
                )
            else:
                raise ValueError(
                    f"We do not support this feature type / encoding combination yet - got {clin_feature_type} and {clin_feature_encoding}"
                )
        elif clin_feature_type == ClinicalFeatureTypes.NUMBER:
            if clin_feature_encoding == ClinicalFeatureEncodings.NORMALIZATION:
                scaler = MinMaxScaler()
                transformed = scaler.fit_transform(clin_feature_df[[col_name]])
                clin_feature_df = pandas.DataFrame(
                    data=transformed, index=index, columns=[col_name]
                )

            elif clin_feature_encoding == ClinicalFeatureEncodings.NONE:
                try:
                    clin_feature_df[[col_name]] = clin_feature_df[[col_name]].astype(
                        float
                    )
                except ValueError as e:
                    print("Error with feature", col_name)
                    raise e
            else:
                raise ValueError(
                    f"We do not support this feature type / encoding combination yet - got {clin_feature_type} and {clin_feature_encoding}"
                )
        else:
            raise ValueError("Feature type not supported yet.")

        all_features.append(clin_feature_df)

    # Every definition may have been skipped above (all value-less); concat of an
    # empty list raises, so return an empty frame the caller already handles.
    if not all_features:
        return pandas.DataFrame()

    return pandas.concat(all_features, axis=1, join="outer")


def check_if_patients_in_dataframe(features_df, patient_ids):
    """Given a features_df that has patient ids as index, check if all patient ids are in the dataframe"""
    for patient_id in patient_ids:
        if patient_id not in features_df.index:
            raise ValueError(f"Patient {patient_id} not found in the dataframe")


def _is_survival_model(model: Model) -> bool:
    label_category = model.label_category
    return (
        label_category is not None
        and label_category.label_type == MODEL_TYPES.SURVIVAL.value
    )


def model_compare_permuation_test(models: List[Model]) -> DataFrame:
    all_comparisons = []

    n_models = len(models)
    for i in range(n_models):
        comparisons_i = []
        for j in range(n_models):
            model_i = models[i]
            model_j = models[j]

            if _is_survival_model(model_i) or _is_survival_model(model_j):
                c_index_i = [score["c-index"] for score in model_i.test_scores_values]
                c_index_j = [score["c-index"] for score in model_j.test_scores_values]

                p_bs_lib = permutation_test_mlxtend(
                    c_index_i,
                    c_index_j,
                    method="approximate",
                    num_rounds=10000,
                    seed=10,
                )
                comparisons_i.append(p_bs_lib)
                continue

            if model_i.test_scores_values and model_j.test_scores_values:
                auc_i = [score["auc"] for score in model_i.test_scores_values]
                auc_j = [score["auc"] for score in model_j.test_scores_values]

                p_bs_lib = permutation_test_mlxtend(
                    auc_i, auc_j, method="approximate", num_rounds=10000, seed=10
                )
                comparisons_i.append(p_bs_lib)
            else:
                comparisons_i.append("no test scores saved - please retrain model")

        all_comparisons.append(comparisons_i)

    df = pd.DataFrame(all_comparisons)
    index_and_columns = [f"model_{i.id}" for i in models]
    df.index = index_and_columns
    df.columns = index_and_columns

    return df
