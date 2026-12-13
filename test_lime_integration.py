import numpy as np
from hotel_predict import predict_booking
from lime_explainer import explain_with_lime

# Default booking used in our application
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

# Generate prediction using our existing model
prediction = predict_booking(booking)

print("\nGenerating LIME explanation...")

# Explain the exact same observation
lime_result = explain_with_lime(
    prediction["input_df"]
)

# Display results
print("\n--- LIME INTEGRATION TEST ---")

print(
    "Application prediction:",
    prediction["cancellation_probability"]
)

print(
    "LIME black-box prediction:",
    lime_result["black_box_probability"]
)

print(
    "LIME surrogate prediction:",
    lime_result["surrogate_probability"]
)

print(
    "Local fidelity R2:",
    lime_result["local_weighted_r2"]
)

print(
    "Absolute prediction gap:",
    lime_result["absolute_gap"]
)

print(
    "Fidelity category:",
    lime_result["fidelity_band"]
)

print("\nTop 3 important features:")

for feature in lime_result["top3"]:
    print(
        feature,
        lime_result["weights"][feature],
        lime_result["conditions"][feature]
    )

print(
    "\nNumber of explained features:",
    len(lime_result["weights"])
)

# Verify prediction consistency
assert np.isclose(
    prediction["cancellation_probability"],
    lime_result["black_box_probability"],
    atol=1e-6,
    rtol=0
), "Prediction mismatch!"

assert len(lime_result["weights"]) == 17

print("\nLIME INTEGRATION TEST PASSED")