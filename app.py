
import streamlit as st
import pycountry
import pandas as pd

from hotel_predict import (
    load_prediction_resources,
    get_categorical_options,
    predict_booking
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Booking Insight",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# 2. APPLICATION STYLING
# ==================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #F4F7F8;
        color: #18343D;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: #18343D;
    }

    .hero {
        background: linear-gradient(
            120deg, #143C43, #246B70
        );
        padding: 36px 40px;
        border-radius: 18px;
        margin-bottom: 28px;
    }

    .hero-title {
        color: #FFFFFF;
        font-size: 36px;
        font-weight: 750;
        letter-spacing: -1px;
        margin-bottom: 6px;
    }

    .hero-subtitle {
        color: #D7ECEC;
        font-size: 16px;
        line-height: 1.6;
    }

    .eyebrow {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        color: #B9DCDC;
        margin-bottom: 12px;
    }

    .section-title {
        font-size: 19px;
        font-weight: 650;
        color: #246B70;
        margin-top: 8px;
        margin-bottom: 4px;
    }

    .section-description {
        font-size: 13px;
        color: #60747C;
        margin-bottom: 16px;
    }

    div[data-testid="stForm"] {
        background-color: #FFFFFF;
        border: 1px solid #DFE7E9;
        border-radius: 16px;
        padding: 24px;
    }

    div[data-testid="stFormSubmitButton"] button {
        background-color: #246B70;
        color: white;
        border: none;
        border-radius: 10px;
        min-height: 48px;
        font-weight: 600;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #194F54;
        color: white;
    }

    .result-card {
        background-color: #FFFFFF;
        border: 1px solid #DFE7E9;
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 18px;
    }

    .result-heading {
        color: #60747C;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 12px;
    }

    .probability-value {
        font-size: 52px;
        font-weight: 750;
        letter-spacing: -2px;
        line-height: 1.2;
    }

    .probability-label {
        color: #60747C;
        font-size: 14px;
        margin-top: 6px;
    }

    .outcome {
        font-size: 20px;
        font-weight: 650;
        margin-top: 18px;
    }

    .probability-track {
        background-color: #E8EEF0;
        height: 12px;
        border-radius: 10px;
        overflow: hidden;
        margin-top: 8px;
        margin-bottom: 18px;
    }

    .probability-fill {
        height: 100%;
        border-radius: 10px;
    }

    .footer {
        text-align: center;
        color: #60747C;
        font-size: 12px;
        margin-top: 30px;
        padding: 18px;
        border-top: 1px solid #DFE7E9;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 3. LOAD SAVED MODEL RESOURCES
# ==================================================

try:
    pipeline, metadata = load_prediction_resources()
    options = get_categorical_options()

except Exception:
    st.error(
        "The prediction service could not be initialized. "
        "Please contact the application administrator."
    )
    st.stop()


# ==================================================
# 4. USER-FRIENDLY CATEGORY LABELS
# ==================================================

MEAL_LABELS = {
    "BB": "Bed & Breakfast",
    "HB": "Half Board",
    "FB": "Full Board",
    "SC": "No meal package"
}

MARKET_LABELS = {
    "Aviation": "Aviation",
    "Complementary": "Complimentary",
    "Corporate": "Corporate",
    "Direct": "Direct booking",
    "Groups": "Group booking",
    "Offline TA/TO": "Offline travel agency / tour operator",
    "Online TA": "Online travel agency",
    "Unknown": "Unknown / Not provided"
}

CHANNEL_LABELS = {
    "Corporate": "Corporate",
    "Direct": "Direct",
    "GDS": "Global distribution system",
    "TA/TO": "Travel agency / tour operator",
    "Unknown": "Unknown / Not provided"
}

SPECIAL_COUNTRY_LABELS = {
    "CN": "China (CN)",
    "CHN": "China (CHN)",
    "TMP": "Timor-Leste (historical code)",
    "Unknown": "Unknown / Not provided",
    "GBR": "United Kingdom",
    "USA": "United States",
    "KOR": "South Korea",
    "RUS": "Russia",
    "IRN": "Iran",
    "TWN": "Taiwan",
    "VNM": "Vietnam",
    "TZA": "Tanzania",
    "BOL": "Bolivia",
    "VEN": "Venezuela"
}


def country_label(code):

    if code in SPECIAL_COUNTRY_LABELS:
        return SPECIAL_COUNTRY_LABELS[code]

    country = pycountry.countries.get(alpha_3=code)

    if country is not None:
        return country.name

    # Preserve any unrecognized original dataset code
    return code


country_options = sorted(
    options["country"],
    key=lambda code: (
        code == "Unknown",
        country_label(code).casefold()
    )
)


def default_index(values, preferred):

    if preferred in values:
        return values.index(preferred)

    return 0


def section_heading(title, description):

    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-description">
            {description}
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 5. APPLICATION HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">
            HOTEL RESERVATION INTELLIGENCE
        </div>
        <div class="hero-title">
            Booking Insight
        </div>
        <div class="hero-subtitle">
            Understand the likelihood of booking cancellation
            and make more informed reservation decisions.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.header("Assess a booking")

st.write(
    "Enter the reservation details below, then select "
    "**Check cancellation risk** to view the prediction."
)


# ==================================================
# 6. BOOKING INPUT FORM
# ==================================================

with st.form("booking_form", clear_on_submit=False):

    # ----------------------------------------------
    # GROUP A: RESERVATION DETAILS
    # ----------------------------------------------

    section_heading(
        "01 · Reservation details",
        "Basic information about the hotel and arrival."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        hotel = st.selectbox(
            "Hotel type",
            options=options["hotel"],
            help="Select the type of hotel being booked."
        )

    with col2:

        lead_time = st.number_input(
            "Days until arrival",
            min_value=0,
            value=90,
            step=1,
            help=(
                "Number of days between making the "
                "reservation and the planned arrival."
            )
        )

    with col3:

        reserved_room_type = st.selectbox(
            "Reserved room type",
            options=options["reserved_room_type"],
            format_func=lambda code: f"Room type {code}",
            help="Room category recorded in the reservation."
        )

    col1, col2 = st.columns(2)

    with col1:

        arrival_date_month = st.selectbox(
            "Arrival month",
            options=options["arrival_date_month"],
            index=default_index(
                options["arrival_date_month"],
                "July"
            )
        )

    with col2:

        arrival_date_day_of_month = st.number_input(
            "Arrival day",
            min_value=1,
            max_value=31,
            value=15,
            step=1,
            key="arrival_day_input",
            help="Day of the month on which the guest arrives."
        )

    st.divider()

    # ----------------------------------------------
    # GROUP B: STAY AND GUEST DETAILS
    # ----------------------------------------------

    section_heading(
        "02 · Stay and guest details",
        "Information about the planned stay and its guests."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        stays_in_weekend_nights = st.number_input(
            "Weekend nights",
            min_value=0,
            value=2,
            step=1,
            help="Number of Saturday and Sunday nights booked."
        )

    with col2:

        stays_in_week_nights = st.number_input(
            "Weekday nights",
            min_value=0,
            value=3,
            step=1,
            help="Number of Monday to Friday nights booked."
        )

    with col3:

        meal = st.selectbox(
            "Meal plan",
            options=options["meal"],
            index=default_index(options["meal"], "BB"),
            format_func=lambda code: MEAL_LABELS.get(
                code, code
            )
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        adults = st.number_input(
            "Adults",
            min_value=1,
            value=2,
            step=1,
            help="Every booking must include at least one adult."
        )

    with col2:

        children = st.number_input(
            "Children",
            min_value=0,
            value=0,
            step=1
        )

    with col3:

        babies = st.number_input(
            "Babies",
            min_value=0,
            value=0,
            step=1
        )

    st.divider()

    # ----------------------------------------------
    # GROUP C: GUEST HISTORY
    # ----------------------------------------------

    section_heading(
        "03 · Guest history",
        "Country information and previous booking history."
    )

    col1, col2 = st.columns(2)

    with col1:

        country = st.selectbox(
            "Guest's country",
            options=country_options,
            index=default_index(country_options, "GBR"),
            format_func=country_label,
            help=(
                "Country recorded in the guest's "
                "reservation information."
            )
        )

    with col2:

        is_repeated_guest = st.radio(
            "Returning guest?",
            options=[0, 1],
            format_func=lambda value: (
                "Yes" if value == 1 else "No"
            ),
            horizontal=True,
            help=(
                "Whether the guest is recorded as "
                "a returning guest."
            )
        )

    col1, col2 = st.columns(2)

    with col1:

        previous_cancellations = st.number_input(
            "Previous cancelled bookings",
            min_value=0,
            value=0,
            step=1,
            help=(
                "Number of previous bookings cancelled "
                "by this guest."
            )
        )

    with col2:

        previous_bookings_not_canceled = st.number_input(
            "Previous bookings not cancelled",
            min_value=0,
            value=0,
            step=1,
            help=(
                "Number of previous bookings that "
                "were not cancelled."
            )
        )

    st.divider()

    # ----------------------------------------------
    # GROUP D: BOOKING CHANNEL
    # ----------------------------------------------

    section_heading(
        "04 · Booking channel",
        "How the reservation was made."
    )

    col1, col2 = st.columns(2)

    with col1:

        market_segment = st.selectbox(
            "Market segment",
            options=options["market_segment"],
            index=default_index(
                options["market_segment"],
                "Online TA"
            ),
            format_func=lambda code: MARKET_LABELS.get(
                code, code
            ),
            help=(
                "The market or customer segment "
                "associated with the booking."
            )
        )

    with col2:

        distribution_channel = st.selectbox(
            "Distribution channel",
            options=options["distribution_channel"],
            index=default_index(
                options["distribution_channel"],
                "TA/TO"
            ),
            format_func=lambda code: CHANNEL_LABELS.get(
                code, code
            ),
            help=(
                "The channel through which the "
                "reservation was received."
            )
        )

    st.markdown(" ")

    submitted = st.form_submit_button(
        "Check cancellation risk",
        use_container_width=True
    )



def highlight_invalid_fields(errors):

    field_errors = {}

    for error in errors:

        if error.startswith("Arrival day must be"):

            field_errors["arrival_day_input"] = error

        elif error == (
            "The booking must include at least one guest."
        ):

            for key in [
                "adults_input",
                "children_input",
                "babies_input"
            ]:

                field_errors[key] = (
                    "Please enter at least one guest."
                )

    css_rules = []

    for key, message in field_errors.items():

        css_rules.append(
            f"""
            .st-key-{key} div[data-baseweb="input"] {{
                border: 2px solid #DC5555 !important;
                background-color: #FFF5F5 !important;
            }}

            .st-key-{key} label p {{
                color: #B42318 !important;
            }}

            .st-key-{key}::after {{
                content: "{message}";
                display: block;
                color: #B42318;
                font-size: 13px;
                margin-top: 5px;
            }}
            """
        )

    if css_rules:

        st.html(
            "<style>"
            + "\n".join(css_rules)
            + "</style>"
        )

# ==================================================
# 7. PROCESS BOOKING SUBMISSION
# ==================================================

if submitted:

    # Clear any previous result
    st.session_state.pop("prediction_result", None)

    # Collect all 17 original features
    booking = {
        "lead_time": lead_time,
        "arrival_date_day_of_month":
            arrival_date_day_of_month,
        "stays_in_weekend_nights":
            stays_in_weekend_nights,
        "stays_in_week_nights":
            stays_in_week_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "is_repeated_guest": is_repeated_guest,
        "previous_cancellations":
            previous_cancellations,
        "previous_bookings_not_canceled":
            previous_bookings_not_canceled,
        "hotel": hotel,
        "arrival_date_month": arrival_date_month,
        "meal": meal,
        "country": country,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "reserved_room_type": reserved_room_type
    }

    try:

        with st.spinner("Assessing your booking..."):

            result = predict_booking(booking)

        st.session_state["prediction_result"] = result

    except ValueError as error:

        errors = str(error).splitlines()

        highlight_invalid_fields(errors)

        st.error("Please correct the highlighted booking information.")

        for message in errors:
            st.write(f"• {message}")

    except Exception:

        st.error(
            "The prediction could not be generated. "
            "Please contact the application administrator."
        )




# ==================================================
# 8. DISPLAY PREDICTION RESULTS
# ==================================================


def display_prediction(result):

    cancellation = result["cancellation_probability"]
    non_cancellation = result["non_cancellation_probability"]

    cancellation_pct = cancellation * 100
    non_cancellation_pct = non_cancellation * 100

    predicted_class = result["predicted_class"]

    if predicted_class == 1:

        outcome = "Booking is likely to be cancelled"
        outcome_color = "#B56D24"

        interpretation = (
            "This booking has a higher chance of being "
            "cancelled than going ahead. You may wish "
            "to follow up with the guest to confirm "
            "their plans."
        )

    else:

        outcome = "Booking is likely to go ahead"
        outcome_color = "#246B70"

        if cancellation >= non_cancellation:

            interpretation = (
                "The estimated chances of cancellation "
                "and the booking going ahead are equal."
            )

        else:

            interpretation = (
                "This booking is more likely to go ahead "
                "than be cancelled. However, there is "
                "still a chance that the guest may "
                "cancel or not show up."
            )

    # Main prediction card
    st.html(
        f"""
        <div class="result-card">

            <div class="result-heading">
                BOOKING PREDICTION
            </div>

            <div class="probability-value"
                 style="color:{outcome_color};">
                {cancellation_pct:.1f}%
            </div>

            <div class="probability-label">
                Estimated chance of cancellation
            </div>

            <div class="outcome"
                 style="color:{outcome_color};">
                {outcome}
            </div>

        </div>
        """
    )

    # Probability comparison card
    st.html(
        f"""
        <div class="result-card">

            <div style="font-weight:600;">
                Cancelled
                <span style="float:right;">
                    {cancellation_pct:.2f}%
                </span>
            </div>

            <div class="probability-track">
                <div class="probability-fill"
                     style="
                        width:{cancellation_pct}%;
                        background-color:#C28A3D;
                     ">
                </div>
            </div>

            <div style="font-weight:600;">
                Not cancelled
                <span style="float:right;">
                    {non_cancellation_pct:.2f}%
                </span>
            </div>

            <div class="probability-track">
                <div class="probability-fill"
                     style="
                        width:{non_cancellation_pct}%;
                        background-color:#398B83;
                     ">
                </div>
            </div>

        </div>
        """
    )

    st.subheader("What does this mean?")

    st.write(interpretation)

    st.caption(
        "This is an estimate, not a guarantee of what "
        "will happen. Cancellation includes bookings "
        "where the guest cancels or does not show up."
    )



# ==================================================
# 9. EXPLAINABILITY INTEGRATION SECTION
# ==================================================


def display_explanations(result):

    from lime_explainer import explain_with_lime, lime_figure
    from shap_explainer import explain_with_shap, shap_figure, compare_lime_shap
    from plain_explanation import build_story, story_chart

    st.divider()

    if result["predicted_class"] == 1:
        st.header("Why might this booking be cancelled?")
    else:
        st.header("Why is this booking likely to go ahead?")

    with st.spinner("Working out the main reasons..."):
        lime_result = explain_with_lime(result["input_df"])
        shap_result = explain_with_shap(result["input_df"])
        agreement = compare_lime_shap(lime_result, shap_result)
        story = build_story(shap_result, agreement, result["input_df"])

    # ================= PART 1: FOR HOTEL STAFF =================
    st.markdown(story["headline"])

    col_up, col_down = st.columns(2)
    with col_up:
        st.markdown("**🔺 Making cancellation more likely**")
        if story["raising"]:
            for text, pts in story["raising"]:
                st.write(f"• {text}  (+{pts:.0f} pts)")
        else:
            st.write("• No detail noticeably raises the risk.")
    with col_down:
        st.markdown("**🔻 Making cancellation less likely**")
        if story["lowering"]:
            for text, pts in story["lowering"]:
                st.write(f"• {text}  ({pts:.0f} pts)")
        else:
            st.write("• No detail noticeably lowers the risk.")

    st.pyplot(story_chart(shap_result, result["input_df"]))
    st.markdown(f"**How sure is this explanation?** {story['confidence']}")
    st.caption("“pts” = percentage points of cancellation risk, compared with a typical booking. "
               "These reasons show what the model relies on, not what causes guests to cancel.")

    # ================= PART 2: FOR REVIEWERS =================
    st.subheader("Technical details")

    with st.expander("LIME explanation"):
        st.pyplot(lime_figure(lime_result))
        c1, c2, c3 = st.columns(3)
        c1.metric("Model prediction f(x)", f"{lime_result['black_box_probability']:.3f}")
        c2.metric("LIME surrogate g(x)", f"{lime_result['surrogate_probability']:.3f}")
        c3.metric("Local weighted fidelity R²", f"{lime_result['local_weighted_r2']:.2f}")
        st.markdown(
            "- **f(x)**: the model's predicted probability of cancellation.\n"
            "- **g(x)**: the prediction of LIME's local linear model for the same booking.\n"
            f"- **R²**: how well that linear model imitates the model near this booking "
            f"(here *{lime_result['fidelity_band']}*; course guide: >0.9 excellent, "
            "0.7–0.9 good, 0.5–0.7 moderate, ≤0.5 poor)."
        )

    with st.expander("SHAP explanation"):
        st.pyplot(shap_figure(shap_result, result["input_df"]))
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Baseline E[f(X)]", f"{shap_result['expected_value']:.3f}")
        s2.metric("Reconstructed output", f"{shap_result['reconstructed_probability']:.3f}")
        s3.metric("Model prediction f(x)", f"{shap_result['model_probability']:.3f}")
        s4.metric("Absolute reconstruction error", f"{shap_result['absolute_reconstruction_error']:.1e}")
        st.markdown(
            f"- **Output scale:** {shap_result['output_scale']}.\n"
            "- **Baseline**: average predicted probability over 20 reference bookings.\n"
            "- Baseline + all SHAP values = **reconstructed output** (should equal f(x))."
        )

    with st.expander("Do LIME and SHAP agree?"):
        a1, a2 = st.columns(2)
        a1.metric("Top-3 feature agreement", f"{agreement['top3_agreement']:.2f}",
                  help="Features in both top-3 lists ÷ 3")
        a2.metric("Directional agreement",
                  "not defined (no shared feature)" if agreement["directional_agreement"] is None
                  else f"{agreement['directional_agreement']:.2f}",
                  help="Share of shared top-3 features pushing in the same direction")
        st.table(pd.DataFrame({"LIME top-3": agreement["lime_top3"],
                               "SHAP top-3": agreement["shap_top3"]}, index=[1, 2, 3]))
        st.caption("LIME asks “what if this detail were different?”, SHAP asks “how does this "
                   "booking differ from a typical one?”, so they can rank details differently.")

# ==================================================
# 10. DISPLAY SAVED SESSION RESULT
# ==================================================

if "prediction_result" in st.session_state:

    st.divider()

    st.header("Booking prediction")

    st.caption(
        "Results correspond to the last submitted booking."
    )

    result = st.session_state["prediction_result"]

    display_prediction(result)

    display_explanations(result)


# ==================================================
# 11. APPLICATION FOOTER
# ==================================================

st.markdown(
    """
    <div class="footer">
        <strong>Booking Insight</strong><br>
        Explainable machine learning for hotel reservations.
        <br><br>
        Predictions support informed decisions and should
        not replace professional judgement or be used to
        unfairly restrict guests.
    </div>
    """,
    unsafe_allow_html=True
)
