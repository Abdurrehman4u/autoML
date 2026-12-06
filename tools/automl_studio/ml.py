import math
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC


def build_model(model, numeric_columns, categorical_columns):
    transformers = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )
    return Pipeline([("prepare", ColumnTransformer(transformers=transformers)), ("model", model)])


def get_valid_targets(data):
    targets = [column for column in data.columns if data[column].dropna().nunique() > 1]
    for name in ("prediction", "target", "label", "outcome", "class", "result"):
        preferred = [column for column in targets if str(column).strip().casefold() == name]
        if preferred:
            return preferred
    return targets


def train_baselines(data, target, task, model_ids=None, excluded_features=None, progress_callback=None):
    from tools.automl_studio.ai import MODEL_IDS

    task_key = task.casefold()
    clean = data.dropna(subset=[target]).copy()
    if len(clean) < 10:
        raise ValueError("At least 10 rows with a target value are needed for a useful holdout comparison.")

    X, y = clean.drop(columns=[target, *(excluded_features or [])], errors="ignore"), clean[target]
    if X.empty:
        raise ValueError("Keep at least one feature column besides the target.")
    if task_key == "regression":
        y = pd.to_numeric(y, errors="coerce")
        valid_rows = y.notna()
        X, y = X.loc[valid_rows], y.loc[valid_rows]
        if y.nunique() < 2:
            raise ValueError("Regression needs at least two distinct numeric target values.")
    elif task_key == "classification":
        if y.nunique() < 2:
            raise ValueError("Classification needs at least two target classes.")
    else:
        raise ValueError("Choose classification or regression.")

    if len(y) < 10:
        raise ValueError("At least 10 usable rows must remain after removing missing or non-numeric targets.")

    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    categorical_columns = X.select_dtypes(exclude="number").columns.tolist()
    test_count = max(1, math.ceil(len(y) * 0.2))
    stratify = None
    if task_key == "classification":
        counts = y.value_counts()
        if counts.min() >= 2 and test_count >= len(counts):
            stratify = y
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )
    except ValueError as error:
        raise ValueError(f"Could not create a train/test split: {error}") from error

    candidates_by_id = {
        "logistic_regression": ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        "linear_svm": ("Linear SVM", LinearSVC(class_weight="balanced")),
        "random_forest_classifier": ("Random Forest", RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")),
        "mlp_classifier": ("Neural Network (MLP)", MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, max_iter=250, random_state=42)),
        "linear_regression": ("Linear Regression", LinearRegression()),
        "random_forest_regressor": ("Random Forest", RandomForestRegressor(n_estimators=150, random_state=42)),
        "mlp_regressor": ("Neural Network (MLP)", MLPRegressor(hidden_layer_sizes=(64,), early_stopping=True, max_iter=250, random_state=42)),
    }
    default_ids = ["logistic_regression", "random_forest_classifier"] if task_key == "classification" else ["linear_regression", "random_forest_regressor"]
    model_ids = model_ids or default_ids
    if any(model_id not in MODEL_IDS[task_key] for model_id in model_ids):
        raise ValueError("The selected model is not supported for this prediction task.")
    candidates = [(model_id, *candidates_by_id[model_id]) for model_id in model_ids]

    rows, predictions, errors = [], {}, []
    for index, (model_id, name, estimator) in enumerate(candidates, start=1):
        if progress_callback:
            progress_callback("start", index, len(candidates), name, model_id)
        model_started = time.perf_counter()
        try:
            pipeline = build_model(estimator, numeric_columns, categorical_columns)
            pipeline.fit(X_train, y_train)
            predicted = pipeline.predict(X_test)
        except (ValueError, TypeError) as error:
            errors.append(f"{name}: {error}")
            if progress_callback:
                progress_callback("error", index, len(candidates), name, model_id, time.perf_counter() - model_started)
            continue
        elapsed = time.perf_counter() - model_started
        if progress_callback:
            progress_callback("done", index, len(candidates), name, model_id, elapsed)

        predictions[name] = predicted
        if task_key == "classification":
            rows.append(
                {
                    "Model": name,
                    "Accuracy": accuracy_score(y_test, predicted),
                    "Weighted F1": f1_score(y_test, predicted, average="weighted", zero_division=0),
                }
            )
        else:
            row = {
                "Model": name,
                "MAE": mean_absolute_error(y_test, predicted),
                "RMSE": math.sqrt(mean_squared_error(y_test, predicted)),
            }
            if y_test.nunique() > 1:
                row["R²"] = r2_score(y_test, predicted)
            rows.append(row)

    if not rows:
        raise ValueError("Neither baseline model could be trained. Check the feature values and target type.")

    results = pd.DataFrame(rows)
    sort_column = "Weighted F1" if task_key == "classification" else "MAE"
    results = results.sort_values(sort_column, ascending=task_key == "regression").reset_index(drop=True)
    best_name = results.loc[0, "Model"]
    predictions_csv = pd.DataFrame({"Actual": y_test.to_numpy(), "Predicted": predictions[best_name]})
    return results, predictions_csv, best_name, errors, len(y_test)
