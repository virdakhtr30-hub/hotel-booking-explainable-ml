
import numpy as np
import matplotlib.pyplot as plt

from hotel_predict import predict_booking
from shap_explainer import explain_with_shap, shap_figure


# Same default booking used in the LIME test
booking = {
    "hotel": "City Hotel",
    "lead_time": 90,
    "arrival_date_month": "July",
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 2,
    "stays_in_week_nights": 3,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "GBR",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A"
}


# Generate prediction
prediction = predict_booking(booking)

print("\nGenerating SHAP explanation...")


# Explain the same observation
shap_result = explain_with_shap(
    prediction["input_df"]
)


# Display results
print("\n--- SHAP INTEGRATION TEST ---")

print(
    "Application prediction:",
    prediction["cancellation_probability"]
)

print(
    "SHAP black-box prediction:",
    shap_result["black_box_probability"]
)

print(
    "SHAP baseline:",
    shap_result["baseline"]
)

print(
    "Sum of SHAP values:",
    shap_result["values"].sum()
)

print(
    "Reconstructed probability:",
    shap_result["reconstructed_probability"]
)

print(
    "Absolute reconstruction error:",
    shap_result["reconstruction_error"]
)

print(
    "Additivity passed:",
    shap_result["additivity_passed"]
)

print(
    "Output scale:",
    shap_result["output_scale"]
)

print("\nTop 3 important features:")

for feature in shap_result["top3"]:
    print(
        feature,
        shap_result["values"][feature]
    )

print(
    "\nNumber of explained features:",
    len(shap_result["values"])
)


# Verify prediction consistency
assert np.isclose(
    prediction["cancellation_probability"],
    shap_result["black_box_probability"],
    atol=1e-6,
    rtol=0
), "Prediction mismatch!"


# Verify SHAP local accuracy
assert shap_result["additivity_passed"], (
    "SHAP reconstruction failed!"
)


# Verify feature count and finite values
assert len(shap_result["values"]) == 17

assert np.isfinite(
    shap_result["values"]
).all()


# Test waterfall visualisation
fig = shap_figure(shap_result)

fig.savefig(
    "test_shap_waterfall.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print("\nWaterfall plot saved successfully.")
print("\nSHAP INTEGRATION TEST PASSED")
