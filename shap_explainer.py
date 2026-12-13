
"""SHAP explanations for the Booking Insight application."""

import json
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from hotel_predict import load_prediction_resources


# --------------------------------------------------
# 1. Saved SHAP resources
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SHAP_DIR = BASE_DIR / "experiments" / "shap"

BACKGROUND_PATH = SHAP_DIR / "background_rows.csv"
CODEBOOK_PATH = SHAP_DIR / "category_codebook.json"
CONFIG_PATH = SHAP_DIR / "run_info.json"


# --------------------------------------------------
# 2. Load reusable resources
# --------------------------------------------------

@lru_cache(maxsize=1)
def _resources():

    pipeline, metadata = load_prediction_resources()

    features = metadata["features"]
    cat_cols = metadata["categorical_features"]

    codebook = json.loads(
        CODEBOOK_PATH.read_text(encoding="utf-8")
    )

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    background_raw = pd.read_csv(
        BACKGROUND_PATH,
        index_col="original_row_index",
        keep_default_na=False,
        na_values=[""]
    )

    background = _encode(
        background_raw,
        features,
        cat_cols,
        codebook
    )

    masker = shap.maskers.Independent(
        background,
        max_samples=len(background)
    )

    return (
        pipeline,
        features,
        cat_cols,
        codebook,
        config,
        masker
    )


# --------------------------------------------------
# 3. Encode original features
# --------------------------------------------------

def _encode(frame, features, cat_cols, codebook):

    encoded = frame[features].copy()

    for c in cat_cols:

        codes = pd.Categorical(
            frame[c],
            categories=codebook[c]
        ).codes

        if (codes < 0).any():
            raise ValueError(
                f"Unknown category for {c}"
            )

        encoded[c] = codes

    return encoded.to_numpy(dtype=float)


# --------------------------------------------------
# 4. Decode and generate cancellation probabilities
# --------------------------------------------------

def _predict_fn(values):

    pipeline, features, cat_cols, codebook, _, _ = (
        _resources()
    )

    values = np.asarray(values, dtype=float)

    frame = pd.DataFrame(
        values,
        columns=features
    )

    for c in cat_cols:

        codes = frame[c].to_numpy()

        if not (
            np.isfinite(codes).all()
            and np.equal(codes, np.rint(codes)).all()
        ):
            raise ValueError(
                f"Invalid category code for {c}"
            )

        codes = codes.astype(int)

        if not (
            (codes >= 0)
            & (codes < len(codebook[c]))
        ).all():
            raise ValueError(
                f"Unexpected category code for {c}"
            )

        frame[c] = [
            codebook[c][i] for i in codes
        ]

    return pipeline.predict_proba(frame)[:, 1]


# --------------------------------------------------
# 5. Generate a local SHAP explanation
# --------------------------------------------------

def explain_with_shap(input_df):

    (
        pipeline,
        features,
        cat_cols,
        codebook,
        config,
        masker
    ) = _resources()

    if len(input_df) != 1:
        raise ValueError(
            "SHAP requires exactly one booking."
        )

    encoded_input = _encode(
        input_df,
        features,
        cat_cols,
        codebook
    )

    # Reconstruct explainer using saved resources
    explainer = shap.PermutationExplainer(
        _predict_fn,
        masker,
        feature_names=features,
        link=shap.links.identity,
        seed=config["seed"]
    )

    explanation = explainer(
        encoded_input,
        max_evals=config["max_evals"]
    )

    values = pd.Series(
        explanation.values[0],
        index=features,
        dtype=float
    )

    baseline = float(
        np.asarray(
            explanation.base_values
        ).reshape(-1)[0]
    )

    probability = float(
        pipeline.predict_proba(
            input_df[features]
        )[0, 1]
    )

    reconstructed = float(
        baseline + values.sum()
    )

    reconstruction_error = abs(
        probability - reconstructed
    )

    tolerance = config["additivity_tolerance"]

    return {
        "values": values,
        "baseline": baseline,
        "black_box_probability": probability,
        "reconstructed_probability": reconstructed,
        "reconstruction_error": reconstruction_error,
        "additivity_passed": (
            reconstruction_error <= tolerance
        ),
        "output_scale": "Cancellation probability",
        "top3": list(
            values.abs()
            .sort_values(
                ascending=False,
                kind="stable"
            )
            .index[:3]
        ),
        "feature_values": (
            input_df.iloc[0][features].to_dict()
        )
    }


# --------------------------------------------------
# 6. Generate SHAP waterfall visualisation
# --------------------------------------------------

def shap_figure(shap_result, top_n=10):

    values = shap_result["values"]
    features = values.index.tolist()

    explanation = shap.Explanation(
        values=values.to_numpy(),
        base_values=shap_result["baseline"],
        data=np.array(
            [
                shap_result["feature_values"][f]
                for f in features
            ],
            dtype=object
        ),
        feature_names=features
    )

    shap.plots.waterfall(
        explanation,
        max_display=top_n,
        show=False
    )

    fig = plt.gcf()

    fig.tight_layout()

    return fig
