
"""Compare local LIME and SHAP explanations."""

import numpy as np


def compare_explanations(lime_result, shap_result):

    lime_weights = lime_result["weights"]
    shap_values = shap_result["values"]

    # Verify that both methods explain the same features
    if set(lime_weights.index) != set(shap_values.index):
        raise ValueError(
            "LIME and SHAP feature sets do not match."
        )

    # Verify that both methods explain the same prediction
    if not np.isclose(
        lime_result["black_box_probability"],
        shap_result["black_box_probability"],
        atol=1e-6,
        rtol=0
    ):
        raise ValueError(
            "LIME and SHAP predictions do not match."
        )

    # Identify the three most important features
    lime_top3 = list(
        lime_weights.abs()
        .sort_values(ascending=False, kind="stable")
        .head(3).index
    )

    shap_top3 = list(
        shap_values.abs()
        .sort_values(ascending=False, kind="stable")
        .head(3).index
    )

    # Identify common important features
    shared_features = [
        feature for feature in lime_top3
        if feature in shap_top3
    ]

    # Calculate top-3 agreement
    top3_agreement = len(shared_features) / 3

    # Compare directions of shared features
    direction_details = []

    for feature in shared_features:

        lime_weight = float(lime_weights[feature])
        shap_value = float(shap_values[feature])

        # Zero contributions have no meaningful direction
        if (
            np.isclose(lime_weight, 0, atol=1e-12)
            or np.isclose(shap_value, 0, atol=1e-12)
        ):
            continue

        same_direction = bool(
            np.sign(lime_weight) == np.sign(shap_value)
        )

        direction_details.append({
            "feature": feature,
            "lime_weight": lime_weight,
            "shap_value": shap_value,
            "same_direction": same_direction
        })

    # Calculate directional agreement
    if direction_details:

        directional_agreement = (
            sum(
                item["same_direction"]
                for item in direction_details
            )
            / len(direction_details)
        )

    else:
        directional_agreement = None

    return {
        "lime_top3": lime_top3,
        "shap_top3": shap_top3,
        "shared_features": shared_features,
        "top3_agreement": top3_agreement,
        "directional_agreement": directional_agreement,
        "direction_details": direction_details
    }
