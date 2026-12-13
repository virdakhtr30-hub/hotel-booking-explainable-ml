"""Plain-language explanation of a prediction for hotel staff (no ML terms).

Built from the SHAP result, because SHAP's contributions add up exactly:
typical booking's risk + all contributions = this booking's risk.
LIME/SHAP agreement is used only to say how confident the explanation is.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MEAL = {"BB": "bed & breakfast", "HB": "half board", "FB": "full board", "SC": "no meal package"}
SEGMENT = {"Online TA": "an online travel agency", "Offline TA/TO": "an offline travel agency / tour operator",
           "Direct": "a direct booking", "Groups": "a group booking", "Corporate": "a corporate booking",
           "Complementary": "a complimentary booking", "Aviation": "an aviation (airline) booking"}
CHANNEL = {"TA/TO": "a travel agency / tour operator", "Direct": "direct contact with the hotel",
           "Corporate": "a corporate channel", "GDS": "a global distribution system"}


def _country(code):
    try:
        import pycountry
        c = pycountry.countries.get(alpha_3=code)
        return c.name if c is not None else code
    except Exception:
        return code


def describe(feature, value):
    """One booking detail as a short, everyday sentence."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    v = value
    s = "" if v == 1 else "s"
    texts = {
        "lead_time": f"Booked {v} day{s} before arrival",
        "arrival_date_day_of_month": f"Arriving on day {v} of the month",
        "stays_in_weekend_nights": f"{v} weekend night{s}",
        "stays_in_week_nights": f"{v} weekday night{s}",
        "adults": f"{v} adult{s}",
        "children": "No children" if v == 0 else f"{v} child{'ren' if v != 1 else ''}",
        "babies": "No babies" if v == 0 else f"{v} bab{'ies' if v != 1 else 'y'}",
        "is_repeated_guest": "Has stayed with the hotel before" if v == 1 else "First stay with the hotel",
        "previous_cancellations": ("Has never cancelled a booking before" if v == 0
                                   else f"Has cancelled {v} booking{s} before"),
        "previous_bookings_not_canceled": ("No completed past bookings" if v == 0
                                           else f"Has completed {v} past booking{s}"),
        "hotel": f"Staying at the {v}",
        "arrival_date_month": f"Arriving in {v}",
        "meal": f"Meal plan: {MEAL.get(v, v)}",
        "country": f"Guest from {_country(v)}",
        "market_segment": f"Booked as {SEGMENT.get(v, v)}",
        "distribution_channel": f"Booked through {CHANNEL.get(v, v)}",
        "reserved_room_type": f"Room type {v}",
    }
    return texts.get(feature, f"{feature}: {v}")


def build_story(shap_result, agreement, input_df, n=3, min_points=0.5):
    """Everything the staff view needs, in plain words and percentage points."""
    row = input_df.iloc[0]
    values = shap_result["values"] * 100          # percentage points
    typical = shap_result["expected_value"] * 100
    this = shap_result["model_probability"] * 100

    order = values.abs().sort_values(ascending=False).index
    raising = [(describe(f, row[f]), values[f]) for f in order
               if values[f] >= min_points][:n]
    lowering = [(describe(f, row[f]), values[f]) for f in order
                if values[f] <= -min_points][:n]

    diff = this - typical
    if abs(diff) < 5:
        compare = "about the same as"
    elif diff < 0:
        compare = "much lower than" if diff <= -20 else "lower than"
    else:
        compare = "much higher than" if diff >= 20 else "higher than"
    headline = (f"This booking has a **{this:.0f}%** chance of being cancelled — "
                f"{compare} a typical booking (**{typical:.0f}%**).")

    shared = len(agreement["shared"])
    if shared >= 2 and agreement["directional_agreement"] == 1:
        confidence = ("**High** — two different explanation methods point to the same "
                      "main reasons.")
    elif shared == 1:
        confidence = ("**Moderate** — the two explanation methods agree on one of the "
                      "three main reasons. Treat the list as a good guide, not a certainty.")
    else:
        confidence = ("**Low** — the two explanation methods highlight different reasons. "
                      "Treat the list as indicative only.")
    return {"headline": headline, "raising": raising, "lowering": lowering,
            "confidence": confidence, "typical": typical, "this": this}


def story_chart(shap_result, input_df, n=6):
    """Simple bar chart: how each main detail moves the risk, in percentage points."""
    row = input_df.iloc[0]
    values = shap_result["values"] * 100
    top = values.abs().sort_values(ascending=False).index[:n][::-1]
    labels = [describe(f, row[f]) for f in top]
    vals = [values[f] for f in top]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(top) + 1.2))
    bars = ax.barh(labels, vals, color=["#C28A3D" if v > 0 else "#398B83" for v in vals])
    ax.axvline(0, color="#18343D", linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax.text(v + (0.4 if v >= 0 else -0.4), bar.get_y() + bar.get_height() / 2,
                f"{v:+.0f} pts", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    lim = max(abs(min(vals)), abs(max(vals))) * 1.35 + 1
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Change in cancellation risk (percentage points)")
    ax.set_title("How the main details change the risk", loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig