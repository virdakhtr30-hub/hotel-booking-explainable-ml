
# Booking Insight — Explainable Machine Learning for Hotel Booking Cancellation Prediction

## 1. Project Overview

Booking Insight is an explainable machine learning application developed as part of our Machine Learning course.

The application predicts the probability of hotel booking cancellation and explains individual predictions using Local Interpretable Model-Agnostic Explanations (LIME) and SHapley Additive exPlanations (SHAP).

The application is designed for hotel staff without technical machine learning knowledge, while also providing detailed visualizations and diagnostic metrics for technical reviewers.

### Project Links

- Application: https://hotel-booking-insight.streamlit.app/
- GitHub: https://github.com/virdakhtr30-hub/hotel-booking-explainable-ml

The complete explainability integration has passed local testing. Final cloud deployment verification is pending.

## 2. Dataset

The project uses the publicly available Hotel Booking Demand dataset.

- Dataset: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- Original paper: https://doi.org/10.1016/j.dib.2018.11.126
- Original authors: Nuno Antonio, Ana de Almeida and Luis Nunes
- Dataset license: https://creativecommons.org/licenses/by/4.0/

| Property | Description |
|---|---|
| Original observations | 119,390 |
| Original columns | 32 |
| Target variable | is_canceled |
| Problem type | Binary classification |
| Class 0 | Not cancelled |
| Class 1 | Cancelled or no-show |
| Selected input features | 17 |
| Numerical features | 10 |
| Categorical features | 7 |
| Development observations after cleaning | 95,809 |
| Held-out test observations after cleaning | 23,401 |

The original raw dataset is excluded from the repository and can be downloaded from the source above.

Prepared datasets are included:

- `data/processed/development_final.csv`
- `data/processed/test_final.csv`

Both prepared datasets contain the 17 selected features, target variable and original row identifiers.

Dataset modifications include splitting, cleaning and feature selection.

### Selected Input Features

| Feature | Description |
|---|---|
| lead_time | Days between booking and scheduled arrival |
| arrival_date_day_of_month | Scheduled arrival day |
| stays_in_weekend_nights | Number of weekend nights |
| stays_in_week_nights | Number of weekday nights |
| adults | Number of adults |
| children | Number of children |
| babies | Number of babies |
| is_repeated_guest | Whether the guest is a returning guest |
| previous_cancellations | Number of previous cancelled bookings |
| previous_bookings_not_canceled | Number of previous non-cancelled bookings |
| hotel | Hotel category |
| arrival_date_month | Scheduled arrival month |
| meal | Selected meal package |
| country | Guest country |
| market_segment | Booking market segment |
| distribution_channel | Booking distribution channel |
| reserved_room_type | Reserved room category |

## 3. Machine Learning Methodology

The modelling workflow consists of:

1. Dataset preparation and quality assessment.
2. Stratified group-aware development/test splitting.
3. Exploratory data analysis.
4. Data cleaning and leakage-aware feature selection.
5. Preprocessing pipeline construction.
6. Controlled feature engineering experiments.
7. Three-fold stratified group-aware cross-validation.
8. Initial model comparison.
9. Hyperparameter tuning.
10. Final model selection using validation ROC-AUC.
11. Final training and held-out test evaluation.
12. Model serialization and loading verification.

Identical selected input patterns were grouped during dataset splitting to reduce the risk of equivalent booking records appearing in both development and test datasets.

Preprocessing was fitted within the training folds during cross-validation.

The final feature set retained the original 17 selected features because additional engineered features provided only a marginal validation improvement.

### Models Compared

- Logistic Regression — interpretable baseline.
- Random Forest — black-box ensemble model.
- XGBoost — gradient-boosted ensemble model.

### Final Model Results

| Model | Validation ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8243 | 0.8236 | 0.7567 | 0.7239 | 0.5477 | 0.6236 |
| Random Forest | 0.8770 | 0.8847 | 0.8022 | 0.8134 | 0.6003 | 0.6908 |
| XGBoost | 0.8776 | 0.8832 | 0.8054 | 0.7913 | 0.6398 | 0.7075 |

### Selected Model

XGBoost was selected based on its highest mean validation ROC-AUC before evaluating the held-out test dataset.

Although Random Forest achieved marginally higher test ROC-AUC, the original model selection was retained to preserve the independence of the held-out test evaluation.

XGBoost also achieved higher test recall and F1-score, with a substantially smaller serialized model artifact.

Compared with Logistic Regression, XGBoost improved predictive performance but sacrificed built-in interpretability. LIME and SHAP were therefore integrated to explain individual predictions.

## 4. Explainable Machine Learning

Both explanation methods explain the same XGBoost output: the predicted probability of cancellation, corresponding to class 1.

Explanations are mapped to the 17 original input features rather than individual one-hot encoded columns.

### 4.1 LIME

LIME approximates the behaviour of the black-box model around an individual booking using a locally weighted interpretable surrogate model.

The implementation uses:

- LimeTabularExplainer.
- Development data as the reference distribution.
- 5,000 perturbed observations per explanation.
- Continuous feature discretization.
- Original categorical feature mappings.
- Random seed 42 for application explanations.

The application displays:

- Local feature importance bar chart.
- Black-box prediction f(x).
- Local surrogate prediction g(x).
- Local weighted fidelity R-squared.
- Qualitative interpretation of local fidelity.

The absolute difference between the black-box and surrogate predictions is also calculated internally.

LIME fidelity measures how closely the local surrogate approximates the black-box model. It is not a measure of the predictive accuracy of XGBoost.

### 4.2 SHAP

SHAP explains a prediction by assigning contributions to individual features relative to a reference baseline.

The implementation uses:

- SHAP PermutationExplainer.
- 20 development observations as background data.
- 10 permutation cycles.
- Maximum evaluation budget of 350.
- Identity link function.
- Random seed 42.
- Reconstruction tolerance of 0.000001.

The application displays:

- Local SHAP waterfall visualization.
- Expected value or reference baseline.
- Original model prediction.
- Reconstructed prediction.
- Absolute reconstruction error.
- Explanation output scale.

SHAP contributions are expressed on the cancellation probability scale.

The reconstructed prediction is calculated as:

    Reconstructed prediction = Expected value + Sum of SHAP values

The absolute reconstruction error is calculated as:

    Reconstruction error = |Model prediction - Reconstructed prediction|

A small reconstruction error verifies the additive reconstruction property but does not establish that the explanation is causal or that every estimated attribution is exact.

### 4.3 LIME and SHAP Agreement

Both methods rank features by absolute contribution magnitude.

Top-3 feature agreement is calculated as:

    Top-3 agreement = Number of shared top-3 features / 3

Directional agreement is calculated as:

    Directional agreement =
        Shared features with matching contribution directions /
        Shared features with comparable non-zero contributions

The application displays both agreement measures as percentages.

Directional agreement is reported as N/A when no meaningful directional comparison is possible.

The application also verifies that both methods explain the same model prediction and use the same feature set.

### 4.4 Explanation Evaluation

The explanation evaluation includes:

- A common random sample of 50 held-out test observations.
- The first 30 observations as the primary evaluation subset.
- LIME local fidelity analysis.
- Black-box and surrogate prediction comparison.
- SHAP reconstruction error analysis.
- Top-3 feature agreement.
- Directional agreement.
- Three representative explanation case studies.
- LIME stability analysis using five random seeds.

Detailed results, visualizations and evaluation records are available in:

- `experiments/lime/`
- `experiments/shap/`

The notebooks contain the corresponding explanation evaluation workflows.

## 5. Application Features

Booking Insight provides:

- A single-booking input form containing all 17 selected features.
- Input validation.
- Cancellation and non-cancellation probabilities.
- Predicted booking outcome.
- Plain-language interpretation of the prediction.
- Comparison against a reference cancellation probability.
- Booking details contributing towards higher or lower predicted risk.
- Expandable LIME technical explanations.
- Expandable SHAP technical explanations.
- Feature and directional agreement metrics.

The main interface is intended for hotel staff. Technical diagnostics are available separately for reviewers.

SHAP contributions in the nontechnical interface are expressed as percentage-point contributions to the model prediction.

## 6. Application Architecture

    Booking Input
         |
         v
    Input Validation
         |
         v
    Saved Preprocessor + Trained XGBoost
         |
         v
    Cancellation Probability
         |
         +------------------+
         |                  |
         v                  v
    Saved LIME         Saved SHAP
    Explainer          Explainer
         |                  |
         +------------------+
                  |
                  v
         Agreement Calculation
                  |
                  v
         Plain-Language Explanation
                  |
                  v
         Streamlit Results Interface

The application loads previously saved model and explainer artifacts.

The trained prediction model is not retrained when a user submits a booking.

### Application Modules

| File | Responsibility |
|---|---|
| app.py | Streamlit interface and application orchestration |
| hotel_predict.py | Model loading, preprocessing, validation and prediction |
| lime_explainer.py | Saved LIME explainer loading, explanation generation and visualization |
| shap_explainer.py | Saved SHAP explainer loading, explanation generation and visualization |
| explanation_comparison.py | Feature and directional agreement calculations |
| plain_explanation.py | Nontechnical explanation generation |
| requirements.txt | Versioned application dependencies |

## 7. Repository Structure

    hotel-booking-explainable-ml/
    |
    |-- artifacts/
    |   |-- xgboost_pipeline.joblib
    |   |-- preprocessor.joblib
    |   |-- xgboost_model.ubj
    |   |-- model_metadata.json
    |   |-- lime_explainer.pkl
    |   |-- shap_explainer.pkl
    |
    |-- data/
    |   |-- processed/
    |       |-- development_final.csv
    |       |-- test_final.csv
    |
    |-- experiments/
    |   |-- lime/
    |   |-- shap/
    |   |-- cv_folds.csv
    |   |-- feature_engineering_results.csv
    |   |-- feature_engineering_fold_results.csv
    |   |-- initial_model_results.csv
    |   |-- initial_model_fold_results.csv
    |   |-- logistic_regression_tuning_results.csv
    |   |-- random_forest_tuning_results.csv
    |   |-- xgboost_tuning_results.csv
    |   |-- final_model_results.csv
    |
    |-- notebooks/
    |   |-- Hotel_Booking_Demand.ipynb
    |   |-- Hotel_Booking_LIME.ipynb
    |   |-- Hotel_Booking_SHAP_Local_Fixed.ipynb
    |
    |-- app.py
    |-- hotel_predict.py
    |-- lime_explainer.py
    |-- shap_explainer.py
    |-- explanation_comparison.py
    |-- plain_explanation.py
    |-- test_lime_integration.py
    |-- test_shap_integration.py
    |-- test_explanation_comparison.py
    |-- requirements.txt
    |-- README.md
    |-- .gitignore

## 8. Installation and Local Execution

### Prerequisites

- Python 3.13.
- Git.
- Access to the GitHub repository.

The final local integration environment uses Python 3.13.7.

### Clone the Repository

```bash
git clone https://github.com/virdakhtr30-hub/hotel-booking-explainable-ml.git
cd hotel-booking-explainable-ml
git switch web-app
```

The final application is intended to be released through the web-app branch.

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The application dependency versions are specified in requirements.txt.

### Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, normally:

http://localhost:8501

Enter the booking information and submit it to generate a prediction and its explanations.

## 9. Saved Artifacts

| Artifact | Purpose |
|---|---|
| xgboost_pipeline.joblib | Original fitted prediction pipeline retained for modelling and explanation experiments |
| preprocessor.joblib | Fitted preprocessing component used by the application |
| xgboost_model.ubj | Trained XGBoost model in native UBJSON format |
| model_metadata.json | Feature definitions, evaluation results and deployment artifact information |
| lime_explainer.pkl | Initialized LIME explainer serialized using Cloudpickle |
| shap_explainer.pkl | Initialized SHAP explainer serialized using Cloudpickle |

The application reconstructs the fitted prediction pipeline from the separately saved preprocessor and native XGBoost model.

The saved explainers are loaded and reused during application execution.

Only load serialized artifacts from trusted sources.

## 10. Reproducibility

### 10.1 Reproduce the Modelling Workflow

The modelling notebook is designed for Google Colab.

1. Download the original dataset from the provided Kaggle link.
2. Create a folder named ML Project - Explainable ML inside MyDrive/Colab Notebooks.
3. Create the data/raw and notebooks subdirectories.
4. Save the original dataset archive as Hotel Booking Demand.zip inside data/raw.
5. Open Hotel_Booking_Demand.ipynb in Google Colab.
6. Mount Google Drive.
7. Execute the modelling cells sequentially.

The notebook covers data preparation, EDA, feature selection, model comparison, hyperparameter tuning, final evaluation and artifact saving.

Saved experiment records are available in experiments/.

### 10.2 Reproduce Explanation Experiments

The following notebooks contain the explanation workflows:

- notebooks/Hotel_Booking_LIME.ipynb
- notebooks/Hotel_Booking_SHAP_Local_Fixed.ipynb

Use the included prepared datasets, trained model and reference data.

Follow the environment setup and execution instructions within each notebook.

The shared evaluation manifest, categorical codebook, background observations and explanation results are available in experiments/shap/ and experiments/lime/.

### 10.3 Regenerate Saved Explainers

The repository already contains initialized explainers. Regeneration is not required for normal application execution.

If regeneration is necessary, execute the following commands from the repository root using the intended application environment:

```bash
python -c "from lime_explainer import save_explainer; save_explainer()"
```

```bash
python -c "from shap_explainer import save_explainer; save_explainer()"
```

These commands regenerate the corresponding explanation artifacts using the existing data and settings.

They do not retrain XGBoost.

Cloudpickle artifacts can be sensitive to Python and dependency versions. Regenerated artifacts should be tested in the environment where they will be used.

## 11. Testing and Verification

### Automated Integration Tests

Run:

```bash
python test_lime_integration.py
python test_shap_integration.py
python test_explanation_comparison.py
```

These tests verify:

- Prediction consistency between the application and explanation methods.
- Original feature mapping.
- SHAP additive reconstruction.
- SHAP waterfall generation.
- Agreement calculations for multiple scenarios.

### Local Verification Results

| Test | Result |
|---|---|
| Dependency compatibility | Passed |
| Saved model loading | Passed |
| Saved LIME explainer loading | Passed |
| Saved SHAP explainer loading | Passed |
| LIME explanation generation | Passed |
| SHAP explanation generation | Passed |
| SHAP reconstruction | Passed |
| Agreement calculation tests | 4/4 passed |
| Sequential LIME reproducibility | Maximum difference 0.0 |
| Sequential SHAP reproducibility | Maximum difference 0.0 |
| Low-cancellation prediction | Passed |
| High-cancellation prediction | Passed |
| Invalid input handling | Passed |
| Previous result replacement | Passed |
| Recovery after invalid input | Passed |

### Example Local Prediction

For the default application booking:

| Metric | Result |
|---|---:|
| Cancellation probability | 0.258201 |
| LIME black-box prediction | 0.258201 |
| LIME surrogate prediction | 0.322491 |
| LIME weighted local fidelity | 0.328332 |
| LIME absolute prediction gap | 0.064290 |
| SHAP baseline | 0.459265 |
| SHAP reconstructed probability | 0.258201 |
| SHAP reconstruction error | 0.0 |
| Top-3 agreement | 0% |
| Directional agreement | N/A |

This example demonstrates that different explanation methods may identify different important features even when explaining the same prediction.

The relatively low LIME fidelity indicates that its local surrogate provides a limited approximation for this particular booking.

## 12. Deployment and Basic MLOps

The application uses Streamlit Community Cloud for hosting.

Deployment configuration:

| Setting | Value |
|---|---|
| Hosting platform | Streamlit Community Cloud |
| Repository | virdakhtr30-hub/hotel-booking-explainable-ml |
| Deployment branch | web-app |
| Entry point | app.py |
| Python version | 3.13 |

The project incorporates basic MLOps practices through:

- Git-based source control.
- Separate contributor branches.
- A dedicated integration-testing branch.
- Versioned dependencies.
- Saved trained model and explainer artifacts.
- Recorded modelling and explanation experiments.
- Automated integration tests.
- Local verification before deployment.
- GitHub-connected cloud deployment.
- Rollback of incomplete application changes.

### Deployment Workflow

    Contributor Branches
             |
             v
    V_integration-testing
             |
             v
    Local Integration Testing
             |
             v
          web-app
             |
             v
    Streamlit Community Cloud

Changes are tested in the integration branch before being released to the deployment branch.

## 13. Deployment Challenges and Resolutions

### 13.1 XGBoost Model Portability

The original Joblib pipeline loaded successfully in Google Colab but failed to load in the local Windows environment with an XGBoost input stream corrupted error.

Identical SHA256 hashes confirmed that the artifact had not been corrupted during transfer. The reported XGBoost versions were also identical.

The fitted preprocessor was therefore saved separately using Joblib, and the trained XGBoost model was exported using its native UBJSON format.

Both components are loaded and reconstructed into a prediction pipeline during application execution.

No model retraining was performed.

Verification results:

- Test observations: 23,401.
- Original test ROC-AUC: 0.8832313708576349.
- Reconstructed pipeline ROC-AUC in Colab: 0.8832313708576349.
- Maximum probability difference in Colab: 0.0.
- Local Windows test ROC-AUC: 0.8832313708576349.
- First five Windows predictions matched Colab within numerical tolerance.

### 13.2 Incomplete Application Deployment

An incomplete LIME integration was committed directly to the deployment branch, triggering an automatic application update before the required module was available.

The application prediction remained functional, but explanation generation failed.

The incomplete changes were reverted to restore the stable application.

A separate integration-testing branch was subsequently used to combine and verify all application components before deployment.

### 13.3 Explainer Serialization

Standard Joblib serialization failed for LIME because its discretizer contained internally defined lambda functions.

Cloudpickle was used to serialize both initialized explainers.

Both saved artifacts loaded successfully in the local environment.

### 13.4 LIME Execution Compatibility

The initially serialized LIME explainer loaded successfully but caused a fatal Python runtime error during explanation generation.

The artifact was regenerated using Python 3.13.7 and Cloudpickle 3.1.3.

The regenerated explainer successfully produced explanations with results identical to those obtained before persistence for the integration test booking.

The prediction model and explanation methodology were unchanged.

The exact underlying compatibility issue was not conclusively established. Final cloud execution must also be verified.

## 14. Limitations

- The dataset does not provide a complete timestamped history of booking modifications.
- Leakage-aware feature selection reduces potential temporal leakage but cannot guarantee that every retained value represents the original booking-time state.
- Group-aware random splitting evaluates generalization to held-out booking groups rather than future time periods.
- Historical booking patterns may not generalize to other hotels, locations or time periods.
- Model probabilities are estimates rather than guaranteed outcomes.
- LIME explanations depend on the local perturbation distribution, random sampling and surrogate fidelity.
- SHAP contributions depend on the selected background data and permutation approximation.
- The SHAP reference baseline is calculated from 20 development observations and is not necessarily representative of the entire dataset.
- Agreement between explanation methods does not establish explanation correctness.
- Feature contributions describe model behaviour rather than causal effects.
- Sequential reproducibility has been verified locally; simultaneous multi-user reproducibility has not been independently tested.

## 15. Contributors

| Contributor | Primary Responsibilities |
|---|---|
| Virda | Dataset preparation, EDA, feature selection, model development, hyperparameter tuning, model evaluation, web application development, integration testing and deployment |
| Zainab | LIME implementation, fidelity analysis, seed stability analysis, LIME-SHAP agreement evaluation, case studies and explanation interface integration |
| Abeera | SHAP implementation, background data preparation, feature mapping, reconstruction evaluation, SHAP visualizations and explanation analysis |

The final application combines the contributions of all team members.