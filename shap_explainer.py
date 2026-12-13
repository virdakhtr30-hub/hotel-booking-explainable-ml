"""SHAP explanations for the Booking Insight app (same settings as the SHAP notebook)."""
import json
import cloudpickle
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from hotel_predict import load_prediction_resources

BASE_DIR = Path(__file__).resolve().parent
BACKGROUND_PATH = BASE_DIR / "experiments" / "shap" / "background_rows.csv"
CODEBOOK_PATH = BASE_DIR / "experiments" / "shap" / "category_codebook.json"
SEED = 42
N_PERMUTATIONS = 10
POSITIVE = 1  # class 1 = Cancelled
ADDITIVITY_TOL = 1e-6
EXPLAINER_PATH = BASE_DIR / "artifacts" / "shap_explainer.pkl"


@lru_cache(maxsize=1)
def _resources():
    """Load once: model, feature lists, codebook and the 20 background bookings."""
    pipeline, metadata = load_prediction_resources()
    features = metadata["features"]
    cat_cols = metadata["categorical_features"]
    codebook = json.loads(CODEBOOK_PATH.read_text(encoding="utf-8"))
    background_raw = pd.read_csv(BACKGROUND_PATH, index_col="original_row_index",
                                 keep_default_na=False, na_values=[""])[features]
    background = _encode(background_raw, features, cat_cols, codebook)
    return pipeline, features, cat_cols, codebook, background


def _encode(frame, features, cat_cols, codebook):
    """Text categories -> numeric codes, as in the SHAP notebook."""
    out = frame[features].copy()
    for c in cat_cols:
        codes = pd.Categorical(frame[c], categories=codebook[c]).codes
        if (codes < 0).any():
            raise ValueError(f"Unknown category for {c}")
        out[c] = codes
    return out.to_numpy(dtype=float)


def _predict_cancel(values):
    """Numeric codes -> text -> model. Returns P(cancel) for each row."""
    pipeline, features, cat_cols, codebook, _ = _resources()
    df = pd.DataFrame(np.asarray(values, dtype=float), columns=features)
    for c in cat_cols:
        codes = np.rint(df[c].to_numpy()).astype(int)
        df[c] = [codebook[c][i] for i in codes]
    return pipeline.predict_proba(df)[:, POSITIVE]


def save_explainer():
    """Build the SHAP explainer ONCE (same settings as the SHAP notebook) and save it.
    Run:  python -c "import shap_explainer; shap_explainer.save_explainer()"
    """
    pipeline, features, cat_cols, codebook, background = _resources()
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.PermutationExplainer(_predict_cancel, masker, feature_names=features,
                                          link=shap.links.identity, seed=SEED)
    with open(EXPLAINER_PATH, "wb") as fh:
        cloudpickle.dump(explainer, fh)
    print("Saved", EXPLAINER_PATH)


@lru_cache(maxsize=1)
def load_explainer():
    """Load the saved SHAP explainer once (no rebuilding at prediction time)."""
    if not EXPLAINER_PATH.is_file():
        raise FileNotFoundError(f"Missing {EXPLAINER_PATH}. Run save_explainer() first.")
    with open(EXPLAINER_PATH, "rb") as fh:
        return cloudpickle.load(fh)


def explain_with_shap(input_df):
    """SHAP explanation of P(cancel) for ONE booking, using the SAVED explainer."""
    pipeline, features, cat_cols, codebook, background = _resources()
    if len(input_df) != 1:
        raise ValueError("SHAP requires exactly one booking.")
    explainer = load_explainer()
    # PermutationExplainer draws random feature orders: reset the seed for every booking
    np.random.seed(SEED)
    x = _encode(input_df, features, cat_cols, codebook)
    res = explainer(x, max_evals=N_PERMUTATIONS * (2 * len(features) + 1))

    values = pd.Series(np.asarray(res.values)[0], index=features)
    baseline = float(np.ravel(res.base_values)[0])
    f_x = float(pipeline.predict_proba(input_df[features])[0, POSITIVE])
    reconstructed = baseline + float(values.sum())
    error = abs(f_x - reconstructed)
    return {
        "values": values,                              # one SHAP value per original feature
        "expected_value": baseline,                    # average P(cancel) over the background
        "reconstructed_probability": reconstructed,    # baseline + sum of SHAP values
        "model_probability": f_x,                      # f(x) from the model
        "absolute_reconstruction_error": error,
        "output_scale": "probability of cancellation (class 1)",
        "top3": list(values.abs().sort_values(ascending=False, kind="stable").index[:3]),
        # same values under the names used in the integration branch
        "baseline": baseline,
        "black_box_probability": f_x,
        "reconstruction_error": error,
        "additivity_passed": error <= ADDITIVITY_TOL,
        "feature_values": input_df.iloc[0][features].to_dict(),
    }


def shap_figure(shap_result, input_df=None, max_display=10, top_n=None):
    """SHAP waterfall: from the baseline to this booking's predicted probability.
    Works as shap_figure(result, input_df) or shap_figure(result, top_n=10)."""
    if top_n is not None:
        max_display = top_n
    feats = shap_result["values"].index
    row = (input_df.iloc[0][feats] if input_df is not None
           else pd.Series(shap_result["feature_values"])[feats])
    shown = np.array([str(int(v)) if isinstance(v, (int, float, np.integer, np.floating))
                      and float(v).is_integer() else str(v) for v in row], dtype=object)
    expl = shap.Explanation(values=shap_result["values"].to_numpy(),
                            base_values=shap_result["expected_value"],
                            data=shown, feature_names=list(shap_result["values"].index))
    plt.figure()
    shap.plots.waterfall(expl, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 0.45 * max_display + 2)
    fig.tight_layout()
    return fig


# def compare_lime_shap(lime_result, shap_result, k=3):
#     """Top-3 agreement (shared/3) and directional agreement on the shared features."""
#     lw, sv = lime_result["weights"], shap_result["values"]
#     top_l = list(lw.abs().sort_values(ascending=False).index[:k])
#     top_s = list(sv.abs().sort_values(ascending=False).index[:k])
#     shared = [f for f in top_l if f in top_s]
#     same = [bool(np.sign(lw[f]) == np.sign(sv[f])) for f in shared]
#     return {
#         "lime_top3": top_l,
#         "shap_top3": top_s,
#         "shared": shared,
#         "top3_agreement": len(shared) / k,
#         "directional_agreement": (sum(same) / len(same)) if shared else None,
#     }