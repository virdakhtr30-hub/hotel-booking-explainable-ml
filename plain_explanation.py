"""Plain-language explanation of a prediction for hotel staff (no ML terms).

Built from the SHAP result, because SHAP's contributions add up exactly:
typical booking's risk + all contributions = this booking's risk.
LIME/SHAP agreement is used only to say how confident the explanation is.
"""
from html import escape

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
        compare = "well below" if diff <= -25 else "below"
    else:
        compare = "well above" if diff >= 25 else "above"
    headline = (f"This booking has a **{this:.0f}%** chance of being cancelled — "
                f"{compare} a typical booking (**{typical:.0f}%**).")
    summary = (f"A typical booking has about a {typical:.0f}% chance of being cancelled. "
               f"The details of this booking move that to {this:.0f}%. "
               "Below are the details that moved it the most.")

    shared = len(agreement["shared"])
    if shared >= 2 and agreement["directional_agreement"] == 1:
        level, level_text = "High", ("Two different explanation methods point to the same "
                                     "main reasons.")
    elif shared == 1:
        level, level_text = "Moderate", ("The two explanation methods agree on one of the three "
                                         "main reasons. Use the list as a good guide, not a certainty.")
    else:
        level, level_text = "Low", ("The two explanation methods highlight different reasons. "
                                    "Use the list as a rough guide only.")
    confidence = f"**{level}** — {level_text}"
    return {"headline": headline, "summary": summary, "raising": raising, "lowering": lowering,
            "confidence": confidence, "level": level, "level_text": level_text,
            "typical": typical, "this": this}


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


# ---------------------------------------------------------------- staff view (HTML cards)

_CSS = """
<style>
.xp-card{background:#FFFFFF;border:1px solid #DFE7E9;border-radius:16px;padding:22px 26px;
         margin-bottom:16px;font-family:inherit;color:#18343D}
.xp-eyebrow{font-size:12px;font-weight:700;letter-spacing:1.5px;color:#60747C;margin-bottom:14px}
.xp-row{display:flex;align-items:center;gap:12px;margin:8px 0}
.xp-row-label{width:150px;font-size:14px;color:#18343D}
.xp-track{flex:1;background:#E8EEF0;height:14px;border-radius:8px;overflow:hidden}
.xp-fill{height:100%;border-radius:8px}
.xp-row-value{width:52px;text-align:right;font-weight:700;font-size:15px}
.xp-text{font-size:14px;color:#60747C;margin-top:12px;line-height:1.55}
.xp-grid{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:16px}
.xp-col{flex:1;min-width:280px;background:#FFFFFF;border:1px solid #DFE7E9;border-radius:16px;
        padding:20px 22px}
.xp-col-title{font-size:15px;font-weight:700;margin-bottom:14px}
.xp-up{color:#B56D24}.xp-down{color:#246B70}
.xp-reason{padding:10px 0;border-top:1px solid #EEF2F3}
.xp-reason:first-of-type{border-top:none}
.xp-reason-top{display:flex;justify-content:space-between;gap:10px;font-size:14px}
.xp-reason-pts{font-weight:700;white-space:nowrap}
.xp-mini{background:#EEF2F3;height:6px;border-radius:4px;margin-top:6px;overflow:hidden}
.xp-mini div{height:100%;border-radius:4px}
.xp-none{font-size:14px;color:#60747C}
.xp-badge{display:inline-block;padding:3px 12px;border-radius:999px;font-size:13px;
          font-weight:700;margin-right:10px}
</style>
"""


def _reason_rows(items, kind, scale):
    if not items:
        return '<div class="xp-none">No detail changes the risk noticeably in this direction.</div>'
    color = "#C28A3D" if kind == "up" else "#398B83"
    verb = "raises" if kind == "up" else "lowers"
    rows = []
    for text, pts in items:
        width = max(4, abs(pts) / scale * 100)
        rows.append(
            f'<div class="xp-reason"><div class="xp-reason-top"><span>{escape(text)}</span>'
            f'<span class="xp-reason-pts xp-{kind}">{verb} by {abs(pts):.0f} pts</span></div>'
            f'<div class="xp-mini"><div style="width:{width:.0f}%;background:{color}"></div></div></div>'
        )
    return "".join(rows)


def staff_view_html(story):
    """Three framed cards: risk compared with a typical booking, the main reasons,
    and how reliable the explanation is. Plain language only."""
    typical, this = story["typical"], story["this"]
    this_color = "#B56D24" if this > typical else "#246B70"
    pts = [abs(p) for _, p in story["raising"] + story["lowering"]] or [1]
    scale = max(pts)
    badge = {"High": ("#E3F4E1", "#2E6B2A"), "Moderate": ("#FFF4DE", "#8A5A00"),
             "Low": ("#FDE8E8", "#9B2C2C")}[story["level"]]
    return _CSS + f"""
<div class="xp-card">
  <div class="xp-eyebrow">THIS BOOKING COMPARED WITH A TYPICAL BOOKING</div>
  <div class="xp-row"><div class="xp-row-label">Typical booking</div>
    <div class="xp-track"><div class="xp-fill" style="width:{typical:.1f}%;background:#AFC2C6"></div></div>
    <div class="xp-row-value" style="color:#60747C">{typical:.0f}%</div></div>
  <div class="xp-row"><div class="xp-row-label"><b>This booking</b></div>
    <div class="xp-track"><div class="xp-fill" style="width:{max(this, 0.8):.1f}%;background:{this_color}"></div></div>
    <div class="xp-row-value" style="color:{this_color}">{this:.0f}%</div></div>
  <div class="xp-text">{escape(story["summary"])}</div>
</div>
<div class="xp-grid">
  <div class="xp-col"><div class="xp-col-title xp-up">▲ Details raising the risk</div>
    {_reason_rows(story["raising"], "up", scale)}</div>
  <div class="xp-col"><div class="xp-col-title xp-down">▼ Details lowering the risk</div>
    {_reason_rows(story["lowering"], "down", scale)}</div>
</div>
<div class="xp-card">
  <div class="xp-eyebrow">HOW RELIABLE IS THIS EXPLANATION?</div>
  <span class="xp-badge" style="background:{badge[0]};color:{badge[1]}">{story["level"]}</span>
  <span style="font-size:14px">{escape(story["level_text"])}</span>
  <div class="xp-text">"Points" are percentage points of cancellation risk. The reasons show what
  the prediction model relies on, not what causes guests to cancel.</div>
</div>
"""