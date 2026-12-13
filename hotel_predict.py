
import json
import math
import calendar
from pathlib import Path
from functools import lru_cache
from numbers import Real

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


# --------------------------------------------------
# 1. Artifact locations
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


# --------------------------------------------------
# 2. Load prediction resources
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_prediction_resources():

    # Load model metadata
    with open(
        ARTIFACTS_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    deployment = metadata["deployment_artifacts"]

    # Load the fitted preprocessor
    preprocessor = joblib.load(
        ARTIFACTS_DIR / deployment["preprocessor"]
    )

    # Load the trained XGBoost model
    model = XGBClassifier()

    model.load_model(
        ARTIFACTS_DIR / deployment["model"]
    )

    # Reconstruct the fitted prediction pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Verify model and metadata consistency
    if list(preprocessor.feature_names_in_) != metadata["features"]:
        raise ValueError(
            "Preprocessor features do not match model metadata."
        )

    transformed_count = len(
        preprocessor.get_feature_names_out()
    )

    if transformed_count != model.n_features_in_:
        raise ValueError(
            "Preprocessor output does not match model input."
        )

    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Unexpected model classes.")

    return pipeline, metadata


# --------------------------------------------------
# 3. Retrieve supported categorical options
# --------------------------------------------------

def get_categorical_options():

    pipeline, metadata = load_prediction_resources()

    preprocessor = pipeline.named_steps["preprocessor"]

    categorical_encoder = (
        preprocessor.named_transformers_["categorical"]
    )

    country_encoder = (
        preprocessor.named_transformers_["country"]
    )

    categorical_features = [
        feature
        for feature in metadata["categorical_features"]
        if feature != "country"
    ]

    options = {}

    for feature, categories in zip(
        categorical_features,
        categorical_encoder.categories_
    ):
        options[feature] = categories.tolist()

    options["country"] = (
        country_encoder.categories_[0].tolist()
    )

    # Arrange months chronologically
    options["arrival_date_month"] = [
        month
        for month in list(calendar.month_name)[1:]
        if month in options["arrival_date_month"]
    ]

    return options


# --------------------------------------------------
# 4. Validate booking information
# --------------------------------------------------

def validate_booking(booking):

    _, metadata = load_prediction_resources()

    options = get_categorical_options()

    errors = []

    # Check required features
    missing_features = [
        feature
        for feature in metadata["features"]
        if feature not in booking
    ]

    if missing_features:
        errors.append(
            "Missing required fields: "
            + ", ".join(missing_features)
        )
        return errors

    # Check unexpected features
    unexpected_features = [
        feature
        for feature in booking
        if feature not in metadata["features"]
    ]

    if unexpected_features:
        errors.append(
            "Unexpected fields: "
            + ", ".join(unexpected_features)
        )

    # Validate numerical features
    for feature in metadata["numerical_features"]:

        value = booking[feature]
        label = feature.replace("_", " ").capitalize()

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value < 0
            or value % 1 != 0
        ):
            errors.append(
                f"{label} must be a non-negative whole number."
            )

    # Validate categorical features
    for feature in metadata["categorical_features"]:

        if booking[feature] not in options[feature]:

            label = feature.replace("_", " ").capitalize()

            errors.append(
                f"Please select a valid option for {label}."
            )

    # Stop before performing additional checks
    # if basic input validation has failed
    if errors:
        return errors

    # Returning guest must be 0 or 1
    if booking["is_repeated_guest"] not in [0, 1]:
        errors.append(
            "Returning guest must be Yes or No."
        )


    # At least one adult is required
    if booking["adults"] < 1:
        errors.append(
            "Every booking must include at least one adult."
        )


    # Validate arrival day for the selected month
    month = booking["arrival_date_month"]
    day = booking["arrival_date_day_of_month"]

    month_number = list(calendar.month_name).index(month)

    # Use a leap year to allow February 29,
    # because arrival year is not a model feature
    maximum_day = calendar.monthrange(
        2024,
        month_number
    )[1]

    if not 1 <= day <= maximum_day:
        errors.append(
            f"Arrival day must be between 1 and "
            f"{maximum_day} for {month}."
        )

    return errors


# --------------------------------------------------
# 5. Generate booking prediction
# --------------------------------------------------

def predict_booking(booking):

    pipeline, metadata = load_prediction_resources()

    # Validate user inputs
    errors = validate_booking(booking)

    if errors:
        raise ValueError("\n".join(errors))

    # Convert booking information into a DataFrame
    input_df = pd.DataFrame(
        [booking],
        columns=metadata["features"]
    )

    # Generate class probabilities
    probabilities = pipeline.predict_proba(input_df)[0]

    # Retrieve predicted class
    predicted_class = int(
        pipeline.predict(input_df)[0]
    )

    # Map probabilities to their corresponding classes
    probability_by_class = {
        int(class_id): float(probability)
        for class_id, probability in zip(
            pipeline.classes_,
            probabilities
        )
    }

    # Prepare prediction results
    result = {
        "predicted_class": predicted_class,

        "predicted_label": metadata["class_labels"][
            str(predicted_class)
        ],

        "cancellation_probability":
            probability_by_class[1],

        "non_cancellation_probability":
            probability_by_class[0],

        "input_df": input_df
    }

    return result
