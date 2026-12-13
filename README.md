# Explainable ML for Hotel Booking Cancellation Prediction

## Project Overview

This project is developed as part of our Machine Learning course.

The objective is to predict hotel booking cancellations using machine
learning and provide interpretable explanations of individual predictions
using LIME and SHAP.

The final application will be developed using Streamlit.

## Dataset

We use the publicly available Hotel Booking Demand dataset.

Dataset source:
https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

Original dataset paper:
https://doi.org/10.1016/j.dib.2018.11.126

- Original observations: 119,390
- Original columns: 32
- Target variable: is_canceled
- Problem type: Binary classification
- Final input features: 17
- Development observations after cleaning: 95,809
- Held-out test observations after cleaning: 23,401

The dataset is not included in this repository.
It can be downloaded from the source provided above.

## Machine Learning Methodology

The modelling workflow includes:

1. Dataset preparation and quality assessment
2. Stratified group-aware development/test splitting
3. Exploratory data analysis
4. Data cleaning and leakage-aware feature selection
5. Preprocessing pipelines
6. Controlled feature engineering experiments
7. Three-fold stratified group-aware cross-validation
8. Initial model comparison
9. Hyperparameter tuning
10. Final model selection using validation ROC-AUC
11. Final training and held-out test evaluation
12. Model artifact serialization and loading verification

## Models

- Logistic Regression (interpretable baseline)
- Random Forest
- XGBoost

## Final Model Results

| Model | Validation ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8243 | 0.8236 | 0.7567 | 0.7239 | 0.5477 | 0.6236 |
| Random Forest | 0.8770 | 0.8847 | 0.8022 | 0.8134 | 0.6003 | 0.6908 |
| XGBoost | 0.8776 | 0.8832 | 0.8054 | 0.7913 | 0.6398 | 0.7075 |

## Selected Model

XGBoost was selected based on its highest mean validation ROC-AUC,
before evaluating the held-out test dataset.

Although Random Forest achieved marginally higher test ROC-AUC,
the original model selection was retained to preserve the independence
of the held-out test evaluation.

XGBoost also achieved higher test recall and F1-score, with a
substantially smaller serialized model artifact.

## Explainable Machine Learning

The next phase of the project will implement:

- Local explanations using LIME
- Local fidelity evaluation
- SHAP probability-based explanations
- SHAP prediction reconstruction
- Mapping explanations to original input features
- Top-three feature agreement
- Directional agreement
- LIME stability analysis across random seeds
- Explanation evaluation on held-out observations

## Repository Structure

    hotel-booking-explainable-ml/
    |-- notebooks/
    |   |-- Hotel_Booking_Demand.ipynb
    |-- experiments/
    |-- artifacts/
    |   |-- xgboost_pipeline.joblib
    |   |-- model_metadata.json
    |-- README.md
    |-- .gitignore

## Reproducing the Modelling Workflow

The notebook is designed for Google Colab.

1. Download the dataset from the Kaggle link above.
2. Create a folder named ML Project - Explainable ML inside
   MyDrive/Colab Notebooks.
3. Create the data/raw and notebooks subdirectories.
4. Save the dataset archive as Hotel Booking Demand.zip
   inside data/raw.
5. Open Hotel_Booking_Demand.ipynb in Google Colab.
6. Mount Google Drive and execute the modelling cells sequentially.

Exact dependency versions and complete application execution
instructions will be added during deployment preparation.

## Limitations

- The dataset does not provide a complete timestamped history of
  booking modifications.
- Feature selection reduces potential temporal leakage but cannot
  guarantee that every retained value represents the original
  booking-time state.
- Group-aware random splitting evaluates generalization to held-out
  booking groups rather than future time periods.
- Predictive associations should not be interpreted as causal effects.

## Project Status

- [x] Dataset preparation
- [x] Exploratory data analysis
- [x] Data cleaning
- [x] Feature selection and preprocessing
- [x] Feature engineering experiments
- [x] Model comparison
- [x] Hyperparameter tuning
- [x] Final model training
- [x] Held-out test evaluation
- [x] Model artifact saving and verification
- [ ] LIME implementation
- [ ] SHAP implementation
- [ ] Explainability evaluation
- [ ] Streamlit application
- [ ] Cloud deployment
- [ ] Final documentation

This project is currently under development.

## Prepared Datasets

- `data/processed/development_final.csv`: 95,809 observations
- `data/processed/test_final.csv`: 23,401 observations

Both datasets contain 17 selected features and the target.
Fitted preprocessing is included in the saved model pipeline.

Dataset source:
https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

Original authors: Nuno Antonio, Ana de Almeida and Luis Nunes.
Paper: https://doi.org/10.1016/j.dib.2018.11.126

License: https://creativecommons.org/licenses/by/4.0/

Modifications: dataset splitting, cleaning and feature selection.


## Application Deployment and Model Portability

### Deployment Artifacts

The application uses the previously trained XGBoost model without retraining.

| Artifact | Purpose |
|---|---|
| `artifacts/xgboost_pipeline.joblib` | Original fitted pipeline retained for model development and explainability experiments in Google Colab. |
| `artifacts/preprocessor.joblib` | Fitted preprocessing component used by the application. |
| `artifacts/xgboost_model.ubj` | Trained XGBoost model saved in its native UBJSON format. |
| `artifacts/model_metadata.json` | Model information, feature definitions, evaluation results and deployment artifact locations. |
| `requirements.txt` | Versioned Python dependencies required by the application. |

### Model Portability Issue and Resolution

The original Joblib pipeline loaded successfully in Google Colab but failed to load in the local Windows environment with an `XGBoostError: input stream corrupted` error.

Identical SHA256 hashes confirmed that the original artifact had not been corrupted during transfer. The reported XGBoost versions were also identical.

To resolve the issue, the fitted preprocessor was saved separately using Joblib, and the trained XGBoost model was exported using XGBoost's native UBJSON format. Both components are loaded and reconstructed into a scikit-learn prediction pipeline at application startup.

No model retraining was performed.

### Verification Results

- Test observations: 23,401
- Original test ROC-AUC: 0.8832313708576349
- Reconstructed pipeline ROC-AUC in Colab: 0.8832313708576349
- Maximum probability difference in Colab: 0.0
- Local Windows test ROC-AUC: 0.8832313708576349
- First five Windows cancellation probabilities matched the Colab results within numerical tolerance.

### Local Development Environment

The application is being developed using Python 3.13 and Streamlit.

Create an isolated Python environment and install the required dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Application development and explainability integration are currently in progress.