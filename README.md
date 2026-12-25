# CardioCare

CardioCare is an educational cardiovascular disease prediction and analytics application built with Flask. It brings a saved machine learning model, aggregate dataset visualizations, and holdout evaluation results together in a responsive dashboard.

## Features

- **Dashboard** — A landing page for the CardioCare workspace.
- **Prediction** — A validated form for 11 inputs that runs the saved model and displays its predicted class.
- **Analytics** — Charts of disease status, age, gender, cholesterol, glucose, blood pressure, lifestyle indicators, and disease comparisons across categories.
- **Model Performance** — Dynamically calculated holdout metrics, a confusion matrix, and classification metrics.
- **About** — Project overview, methodology, limitations, and educational context.

## Technologies

- Python and Flask
- HTML, CSS, and JavaScript
- Chart.js for analytics and performance charts
- pandas and NumPy for data processing
- scikit-learn for model evaluation and data splitting
- joblib for loading the saved model

Chart.js and the web fonts are loaded from external services. Chart rendering and the preferred fonts require network access.

## Project structure

```text
Cardiovascular-Disease-Prediction/
├── app.py
├── .gitignore
├── README.md
├── requirements-model-compat.txt
├── cardio_train (1).csv
├── models/
│   └── cardio_model.pkl
├── static/
│   ├── app.js
│   └── style.css
└── templates/
    ├── index.html
    ├── prediction.html
    ├── analytics.html
    ├── model_performance.html
    └── about.html
```

## Environment setup

The saved model was tested with Python 3.13.17 and scikit-learn 1.6.1 in the isolated compatibility environment. Use the pinned dependency file to reproduce that environment.

From the project root in Windows PowerShell, create the environment if it does not already exist:

```powershell
py -3.13 -m venv .venv-model-compat
.\.venv-model-compat\Scripts\python.exe -m pip install -r requirements-model-compat.txt
```

## Model and dataset

The application expects the saved model at `models/cardio_model.pkl`. Prediction and model evaluation use this artifact without retraining it.

Analytics and Model Performance also require the cardiovascular CSV, such as `cardio_train (1).csv` in the project root. The application supports semicolon- and comma-separated files with the expected columns.

If redistribution permissions are not confirmed, obtain authorized copies of the model and dataset separately and place them at the paths above. Only load a model artifact from a trusted source.

## Run locally

From the project root, run:

```powershell
.\.venv-model-compat\Scripts\python.exe app.py
```

Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/) in your browser. This command starts the local Flask development server.

## Model performance

The saved model was evaluated on a stratified 20% test split using `random_state=42`. Age was converted from days to years, and `id` was excluded. The positive class is `cardio = 1`.

| Metric | Holdout result |
|---|---:|
| Accuracy | 73.46% |
| Precision | 75.56% |
| Recall | 69.30% |
| F1-score | 72.29% |
| ROC-AUC | 0.8007 |

The Model Performance page calculates metrics from the saved model and available dataset. Results depend on the artifacts and evaluation environment.

## Educational disclaimer

CardioCare is for educational purposes only. It is not a medical diagnostic tool and has not been clinically validated. Predictions and model probabilities should not be used for medical decisions.
