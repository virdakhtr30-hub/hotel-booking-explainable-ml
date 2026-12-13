
import numpy as np
import pandas as pd

from explanation_comparison import compare_explanations


features = [
    "country",
    "lead_time",
    "meal",
    "hotel",
    "previous_cancellations",
    "is_repeated_guest"
]


def run_test(
    name,
    lime_weights,
    shap_values,
    expected_top3,
    expected_direction
):

    lime_result = {
        "weights": pd.Series(
            lime_weights, index=features
        ),
        "black_box_probability": 0.2582
    }

    shap_result = {
        "values": pd.Series(
            shap_values, index=features
        ),
        "black_box_probability": 0.2582
    }

    result = compare_explanations(
        lime_result, shap_result
    )

    assert np.isclose(
        result["top3_agreement"],
        expected_top3
    )

    if expected_direction is None:
        assert result["directional_agreement"] is None
        direction = "N/A"
    else:
        assert np.isclose(
            result["directional_agreement"],
            expected_direction
        )

        direction = (
            f"{result['directional_agreement']:.2%}"
        )

    print(f"\n{name}")
    print("LIME top 3:", result["lime_top3"])
    print("SHAP top 3:", result["shap_top3"])
    print("Shared features:", result["shared_features"])
    print(f"Top-3 agreement: {result['top3_agreement']:.2%}")
    print("Directional agreement:", direction)
    print("PASSED")


# Test 1: No common features
run_test(
    "Test 1 - No agreement",
    [0.30, -0.20, 0.10, 0.01, 0.01, 0.01],
    [0.01, 0.01, 0.01, 0.30, -0.20, 0.10],
    0,
    None
)


# Test 2: Partial agreement
run_test(
    "Test 2 - Partial agreement",
    [0.30, -0.20, 0.10, 0.01, 0.01, 0.01],
    [0.30, 0.20, 0.01, -0.10, 0.01, 0.01],
    2 / 3,
    0.5
)


# Test 3: Complete agreement
run_test(
    "Test 3 - Complete agreement",
    [0.30, -0.20, 0.10, 0.01, 0.01, 0.01],
    [0.25, -0.15, 0.12, 0.01, 0.01, 0.01],
    1,
    1
)


# Test 4: Same features, opposite directions
run_test(
    "Test 4 - Opposite directions",
    [0.30, -0.20, 0.10, 0.01, 0.01, 0.01],
    [-0.25, 0.15, -0.12, 0.01, 0.01, 0.01],
    1,
    0
)


print("\nALL COMPARISON TESTS PASSED")
