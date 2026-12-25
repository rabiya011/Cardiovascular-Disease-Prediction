"""Flask entry point for the CardioCare dashboard and prediction page."""
import logging
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

app = Flask(__name__)
app.config["SECRET_KEY"] = "cardiocare-local-development-key"

MODEL_PATH = Path(__file__).resolve().parent / "models" / "cardio_model.pkl"
PROJECT_DIR = Path(__file__).resolve().parent
_performance_cache = {"key": None, "value": None}
MODEL_FEATURES = (
    "age", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active",
)


DATA_COLUMNS = {
    "cardio", "age", "gender", "cholesterol", "gluc", "ap_hi", "ap_lo",
    "smoke", "alco", "active",
}


class DatasetError(ValueError):
    """A CSV cannot be used as the cardiovascular dataset."""


def read_dataset(path, *, nrows=None):
    """Read and validate a cardiovascular CSV, accepting both common separators."""
    try:
        data = pd.read_csv(path, sep=";", nrows=nrows)
        if len(data.columns) == 1:
            data = pd.read_csv(path, nrows=nrows)
    except pd.errors.EmptyDataError as exc:
        raise DatasetError("The cardiovascular CSV is empty.") from exc
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DatasetError("The cardiovascular CSV could not be read. Check its format.") from exc

    if not DATA_COLUMNS.issubset(data.columns):
        raise DatasetError("The CSV does not contain all required cardiovascular dataset columns.")
    if data.empty:
        raise DatasetError("The cardiovascular CSV contains no data rows.")
    return data


def discover_dataset():
    """Find a usable dataset and explain why none was found when possible."""
    csv_files = []
    excluded_dirs = {"venv", ".git", "__pycache__", "node_modules"}
    for current_dir, directories, filenames in os.walk(PROJECT_DIR):
        directories[:] = [name for name in directories if name.lower() not in excluded_dirs
                          and not name.lower().startswith(".venv")]
        csv_files.extend(
            Path(current_dir) / filename
            for filename in filenames
            if filename.lower().endswith(".csv")
        )
    csv_files.sort()
    csv_files.sort(key=lambda path: ("cardio" not in path.name.lower(), path.name.lower()))
    first_error = None
    for path in csv_files:
        try:
            read_dataset(path, nrows=1)
            return path, None
        except DatasetError as exc:
            if first_error is None:
                first_error = str(exc)
    return None, first_error or "The cardiovascular CSV was not found. Add cardio_train (1).csv beside app.py."


def find_dataset():
    """Return the path of the first usable cardiovascular CSV, if available."""
    return discover_dataset()[0]


def count_series(series, labels=None):
    """Return aggregate category counts only, never individual records."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    counts = clean.value_counts().sort_index()
    return {
        "labels": [labels.get(int(value), str(int(value))) if labels else str(int(value)) for value in counts.index],
        "values": [int(value) for value in counts.values],
    }


def analytics_summary(data):
    """Build chart-ready aggregates from a validated dataframe."""
    frame = data.copy()
    ages = pd.to_numeric(frame["age"], errors="coerce")
    age_note = "Age in years"
    if ages.notna().any() and ages.max() > 120 and ages.median() > 120:
        ages = ages / 365.25
        age_note = "Age in years (converted from dataset days)"

    age_values = ages.dropna().to_numpy()
    age_counts, age_edges = np.histogram(age_values, bins=12) if len(age_values) else ([], [])
    age_chart = {
        "labels": [f"{age_edges[i]:.0f}–{age_edges[i + 1]:.0f}" for i in range(len(age_counts))],
        "values": [int(value) for value in age_counts],
    }

    bp_values = []
    bp_columns = []
    for column, label in (("ap_hi", "Systolic"), ("ap_lo", "Diastolic")):
        values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy()
        bp_values.extend(values.tolist())
        bp_columns.append((label, values))
    if bp_values:
        _, edges = np.histogram(bp_values, bins=12)
        bp_labels = [f"{edges[i]:.0f}–{edges[i + 1]:.0f}" for i in range(len(edges) - 1)]
        bp_series = [{"label": label, "values": [int(v) for v in np.histogram(values, bins=edges)[0]]}
                     for label, values in bp_columns]
    else:
        bp_labels, bp_series = [], []

    disease = pd.to_numeric(frame["cardio"], errors="coerce")
    disease_counts = count_series(disease, {0: "No disease (0)", 1: "Disease (1)"})
    categories = {
        "gender": ("Gender", None),
        "cholesterol": ("Cholesterol", {1: "Normal (1)", 2: "Above normal (2)", 3: "Well above normal (3)"}),
        "gluc": ("Glucose", {1: "Normal (1)", 2: "Above normal (2)", 3: "Well above normal (3)"}),
        "smoke": ("Smoking", {0: "No", 1: "Yes"}),
        "alco": ("Alcohol consumption", {0: "No", 1: "Yes"}),
        "active": ("Physical activity", {0: "No", 1: "Yes"}),
    }
    distributions = {key: {"title": title, **count_series(frame[key], labels)}
                     for key, (title, labels) in categories.items()}

    comparisons = {}
    for key, (title, labels) in categories.items():
        working = pd.DataFrame({"category": pd.to_numeric(frame[key], errors="coerce"), "cardio": disease}).dropna()
        grouped = working.groupby("category")["cardio"].agg(["count", "sum"]).sort_index()
        comparisons[key] = {
            "title": title,
            "labels": [labels.get(int(value), str(int(value))) if labels else str(int(value)) for value in grouped.index],
            "values": [round(float(row["sum"]) / int(row["count"]) * 100, 1) for _, row in grouped.iterrows()],
        }

    return {
        "records": int(len(frame)),
        "disease_cases": int((disease == 1).sum()),
        "age_note": age_note,
        "charts": {
            "disease": disease_counts,
            "age": age_chart,
            "gender": distributions["gender"],
            "cholesterol": distributions["cholesterol"],
            "glucose": distributions["gluc"],
            "lifestyle": {key: distributions[key] for key in ("smoke", "alco", "active")},
            "blood_pressure": {"labels": bp_labels, "series": bp_series},
            "comparisons": comparisons,
        },
    }


def load_model():
    """Load the existing trained model only when a prediction is requested."""
    return joblib.load(MODEL_PATH)


def evaluate_saved_model(dataset_path):
    """Evaluate the existing estimator on the specified stratified holdout."""
    key = (
        MODEL_PATH.stat().st_mtime_ns,
        MODEL_PATH.stat().st_size,
        dataset_path.stat().st_mtime_ns,
        dataset_path.stat().st_size,
    )
    if _performance_cache["key"] == key:
        return _performance_cache["value"]

    result = {"metrics": None, "error": None}
    try:
        model = load_model()
        data = read_dataset(dataset_path)
        if "cardio" not in data.columns or "age" not in data.columns:
            raise ValueError("The CSV must include age and cardio columns.")
        if "id" in data.columns:
            data = data.drop(columns=["id"])
        if not set(MODEL_FEATURES).issubset(data.columns):
            raise ValueError("The dataset is missing one or more model input features.")

        data["age"] = (pd.to_numeric(data["age"], errors="raise") / 365.25).round(1)
        y = pd.to_numeric(data.pop("cardio"), errors="raise").astype(int)
        X = data.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="raise")
        serialized_features = getattr(model, "feature_names_in_", None)
        if serialized_features is not None and list(serialized_features) != list(MODEL_FEATURES):
            raise ValueError("The dataset feature order does not match the saved model.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        # X_train/y_train are intentionally not used to fit or refit the saved estimator.
        del X_train, y_train
        predictions = np.asarray(model.predict(X_test)).reshape(-1)
        if not set(np.unique(predictions)).issubset({0, 1}):
            raise ValueError("The saved model did not return cardio classes 0 and 1.")

        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
            "test_records": int(len(y_test)),
            "train_records": int(len(y) - len(y_test)),
            "class_report": {},
            "roc_auc": None,
            "roc_auc_method": None,
        }
        for class_value, class_name in ((0, "No disease (0)"), (1, "Disease present (1)")):
            actual = y_test == class_value
            predicted = predictions == class_value
            tp = int((actual & predicted).sum())
            fp = int((~actual & predicted).sum())
            fn = int((actual & ~predicted).sum())
            support = int(actual.sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / support if support else 0.0
            metrics["class_report"][class_name] = {
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                "support": support,
            }

        raw_classes = getattr(model, "classes_", None)
        classes = list(raw_classes) if raw_classes is not None else []
        try:
            if callable(getattr(model, "predict_proba", None)):
                probabilities = np.asarray(model.predict_proba(X_test))
                if probabilities.ndim == 2 and 1 in classes:
                    positive_index = classes.index(1)
                    metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities[:, positive_index]))
                    metrics["roc_auc_method"] = "predict_proba"
            elif callable(getattr(model, "decision_function", None)):
                scores = np.asarray(model.decision_function(X_test))
                if scores.ndim == 1:
                    if len(classes) == 2 and classes[1] == 0:
                        scores = -scores
                    metrics["roc_auc"] = float(roc_auc_score(y_test, scores))
                    metrics["roc_auc_method"] = "decision_function"
                elif scores.ndim == 2 and 1 in classes:
                    metrics["roc_auc"] = float(roc_auc_score(y_test, scores[:, classes.index(1)]))
                    metrics["roc_auc_method"] = "decision_function"
        except (ValueError, TypeError, AttributeError):
            # ROC-AUC is optional; keep the other evaluation metrics if this
            # estimator's score output is unavailable or not binary-compatible.
            logging.info("ROC-AUC was skipped because the model score was unsuitable.")
        result["metrics"] = metrics
    except Exception as exc:
        logging.exception("Saved model evaluation failed")
        detail = str(exc)
        if isinstance(exc, ModuleNotFoundError):
            result["error"] = f"The saved model requires the missing Python module '{exc.name}'. Install or restore the dependency used when the model was saved."
        elif isinstance(exc, ValueError):
            result["error"] = detail
        else:
            result["error"] = "The saved model could not be evaluated in this environment. Check its training dependencies and feature compatibility."

    if result["metrics"] is not None:
        _performance_cache["key"] = key
        _performance_cache["value"] = result
    return result


@app.route("/")
def home():
    """Render the dashboard homepage."""
    return render_template("index.html")


@app.route("/analytics")
def analytics():
    """Show aggregate cardiovascular charts when the source CSV is present."""
    dataset_path, data_error = discover_dataset()
    summary = None
    if dataset_path is not None:
        try:
            data = read_dataset(dataset_path)
        except DatasetError as exc:
            data_error = str(exc)
        else:
            summary = analytics_summary(data)

    evaluation_file_exists = any(
        path.is_file() for pattern in ("*evaluation*.json", "*metrics*.json", "*results*.json", "*evaluation*.csv", "*metrics*.csv")
        for path in PROJECT_DIR.glob(pattern)
    )
    return render_template(
        "analytics.html",
        summary=summary,
        data_error=data_error,
        dataset_name=dataset_path.name if dataset_path else None,
        evaluation_file_exists=evaluation_file_exists,
    )


@app.route("/model-performance")
def model_performance():
    """Show genuine holdout metrics for the existing saved estimator."""
    dataset_path, dataset_error = discover_dataset()
    evaluation = None
    page_error = None
    if dataset_path is None:
        page_error = dataset_error
    elif not MODEL_PATH.is_file():
        page_error = "The saved model file was not found at models/cardio_model.pkl."
    else:
        evaluation = evaluate_saved_model(dataset_path)

    return render_template(
        "model_performance.html",
        metrics=evaluation["metrics"] if evaluation else None,
        evaluation_error=evaluation["error"] if evaluation else page_error,
        dataset_name=dataset_path.name if dataset_path else None,
    )


@app.route("/about")
def about():
    """Render project documentation and methodology."""
    return render_template("about.html")


@app.route("/predict", methods=["GET", "POST"])
def prediction():
    """Render the prediction form and run the existing model on valid input."""
    values = request.form.to_dict() if request.method == "POST" else {}
    errors = []
    result = None

    if request.method == "POST":
        fields = (
            ("age", "Age", 1, 120, int),
            ("gender", "Gender", 1, 2, int),
            ("height", "Height", 50, 250, int),
            ("weight", "Weight", 10, 400, float),
            ("ap_hi", "Systolic blood pressure", 50, 300, int),
            ("ap_lo", "Diastolic blood pressure", 30, 200, int),
            ("cholesterol", "Cholesterol", 1, 3, int),
            ("gluc", "Glucose", 1, 3, int),
            ("smoke", "Smoking", 0, 1, int),
            ("alco", "Alcohol consumption", 0, 1, int),
            ("active", "Physical activity", 0, 1, int),
        )
        parsed = {}
        for name, label, minimum, maximum, converter in fields:
            raw = values.get(name, "").strip()
            try:
                number = converter(raw)
                if not math.isfinite(number) or number < minimum or number > maximum:
                    raise ValueError
                parsed[name] = number
            except (TypeError, ValueError):
                errors.append(f"{label} must be between {minimum} and {maximum}.")

        if not errors and parsed["ap_hi"] <= parsed["ap_lo"]:
            errors.append("Systolic blood pressure must be higher than diastolic blood pressure.")

        if not errors:
            # Preserve the exact order and names serialized with the model.
            features = pd.DataFrame(
                [[parsed[name] for name in MODEL_FEATURES]],
                columns=MODEL_FEATURES,
                dtype=float,
            )
            try:
                model = load_model()
                predicted_class = model.predict(features)[0]
                if predicted_class not in (0, 1, 0.0, 1.0):
                    raise ValueError("The model returned an unsupported class label.")

                result = {"positive": int(predicted_class) == 1}
                if callable(getattr(model, "predict_proba", None)):
                    probabilities = model.predict_proba(features)
                    classes = getattr(model, "classes_", None)
                    if probabilities is not None and len(probabilities) and classes is not None:
                        matches = [i for i, label in enumerate(classes) if label == predicted_class]
                        if matches:
                            result["probability"] = float(probabilities[0][matches[0]])
            except ModuleNotFoundError as exc:
                logging.exception("CardioCare model dependency is missing")
                errors.append(
                    f"The saved model requires the missing Python module '{exc.name}'. "
                    "Restore the model's original dependency environment."
                )
            except Exception:
                logging.exception("CardioCare model prediction failed")
                errors.append(
                    "The saved model could not run in this environment. Check that its training dependencies are installed."
                )

    return render_template("prediction.html", values=values, errors=errors, result=result)


if __name__ == "__main__":
    app.run(debug=True)
