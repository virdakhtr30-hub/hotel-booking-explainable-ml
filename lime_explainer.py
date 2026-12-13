"""LIME explanations for the Booking Insight app (LIME owner: Zainab)."""
import json
import cloudpickle
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from hotel_predict import load_prediction_resources

BASE_DIR = Path(__file__).resolve().parent
DEV_PATH = BASE_DIR / "data" / "processed" / "development_final.csv"
CODEBOOK_PATH = BASE_DIR / "experiments" / "shap" / "category_codebook.json"
SEED = 42
NUM_SAMPLES = 5000
POSITIVE = 1
EXPLAINER_PATH = BASE_DIR / "artifacts" / "lime_explainer.pkl"


@lru_cache(maxsize=1)
def _resources():
    """Model, feature lists and codebook (needed at prediction time)."""
    pipeline, metadata = load_prediction_resources()
    features = metadata["features"]
    cat_cols = metadata["categorical_features"]
    codebook = json.loads(CODEBOOK_PATH.read_text(encoding="utf-8"))
    return pipeline, features, cat_cols, codebook


def save_explainer():
    """Build the LIME explainer from the development data ONCE and save it to artifacts/.
    Run:  python -c "import lime_explainer; lime_explainer.save_explainer()"
    """
    pipeline, features, cat_cols, codebook = _resources()
    dev = pd.read_csv(DEV_PATH, index_col="original_row_index",
                      keep_default_na=False, na_values=[""])
    X_dev = _encode(dev[features], features, cat_cols, codebook)
    # LIME cannot use missing values (3 'children' values): fill with the median
    X_dev = np.where(np.isnan(X_dev), np.nanmedian(X_dev, axis=0), X_dev)
    cat_positions = [features.index(c) for c in cat_cols]
    explainer = LimeTabularExplainer(
        training_data=X_dev, feature_names=features,
        class_names=["Not Cancelled", "Cancelled"],
        categorical_features=cat_positions,
        categorical_names={i: codebook[c] for i, c in zip(cat_positions, cat_cols)},
        mode="classification", discretize_continuous=True, random_state=SEED)
    # joblib/pickle cannot save LIME explainers (they contain lambdas); cloudpickle can
    with open(EXPLAINER_PATH, "wb") as fh:
        cloudpickle.dump(explainer, fh)
    print("Saved", EXPLAINER_PATH)


@lru_cache(maxsize=1)
def load_explainer():
    """Load the saved LIME explainer once (no rebuilding at prediction time)."""
    if not EXPLAINER_PATH.is_file():
        raise FileNotFoundError(f"Missing {EXPLAINER_PATH}. Run save_explainer() first.")
    with open(EXPLAINER_PATH, "rb") as fh:
        return cloudpickle.load(fh)


def _encode(frame, features, cat_cols, codebook):
    out = frame[features].copy()
    for c in cat_cols:
        codes = pd.Categorical(frame[c], categories=codebook[c]).codes
        if (codes < 0).any():
            raise ValueError(f"Unknown category for {c}")
        out[c] = codes
    return out.to_numpy(dtype=float)


def _predict_fn(arr):
    pipeline, features, cat_cols, codebook = _resources()
    df = pd.DataFrame(arr, columns=features)
    for c in cat_cols:
        codes = np.rint(df[c].to_numpy()).astype(int)
        df[c] = [codebook[c][i] for i in codes]
    return pipeline.predict_proba(df)


def fidelity_band(r2):
    if r2 > 0.9:
        return "excellent"
    if r2 > 0.7:
        return "good"
    if r2 > 0.5:
        return "moderate"
    return "poor"


def explain_with_lime(input_df, seed=SEED, num_samples=NUM_SAMPLES):
    """LIME explanation of P(cancel) for ONE booking, using the SAVED explainer."""
    pipeline, features, cat_cols, codebook = _resources()
    explainer = load_explainer()
    # Reset the random generator so every booking gets a reproducible explanation
    # (the explainer, its discretizer and its regression share this one generator)
    explainer.random_state.seed(seed)
    x = _encode(input_df, features, cat_cols, codebook)[0]
    exp = explainer.explain_instance(x, _predict_fn, labels=(POSITIVE,),
                                     num_features=len(features), num_samples=num_samples)
    weights = pd.Series(0.0, index=features)
    conditions = {}
    for (condition, _), (i, w) in zip(exp.as_list(label=POSITIVE), exp.as_map()[POSITIVE]):
        weights[features[i]] = float(w)
        conditions[features[i]] = condition
    f_x = float(exp.predict_proba[POSITIVE])
    g_x = float(np.ravel(exp.local_pred)[0])
    r2 = float(exp.score)
    return {"weights": weights, "conditions": conditions, "black_box_probability": f_x,
            "surrogate_probability": g_x, "absolute_gap": abs(f_x - g_x),
            "local_weighted_r2": r2, "fidelity_band": fidelity_band(r2),
            "top3": list(weights.abs().sort_values(ascending=False).index[:3])}


def lime_figure(lime_result, top_n=10):
    """Bar chart of the largest LIME weights (red = towards cancellation, teal = away)."""
    w = lime_result["weights"]
    top = w.abs().sort_values(ascending=False).index[:top_n][::-1]
    labels = [lime_result["conditions"][f] for f in top]
    values = [w[f] for f in top]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(top) + 1.2))
    ax.barh(labels, values, color=["#C0504D" if v > 0 else "#246B70" for v in values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("LIME weight (effect on probability of cancellation)")
    ax.set_title(f"LIME explanation — local fidelity R² = {lime_result['local_weighted_r2']:.2f}")
    fig.tight_layout()
    return fig