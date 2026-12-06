import json

import pandas as pd
from groq import Groq


MODEL_IDS = {
    "classification": {
        "logistic_regression": ("Logistic Regression", "LogisticRegression(max_iter=1000, class_weight='balanced')"),
        "linear_svm": ("Linear SVM", "LinearSVC(class_weight='balanced')"),
        "random_forest_classifier": ("Random Forest", "RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced')"),
        "mlp_classifier": ("Neural Network (MLP)", "MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, max_iter=250, random_state=42)"),
    },
    "regression": {
        "linear_regression": ("Linear Regression", "LinearRegression()"),
        "random_forest_regressor": ("Random Forest", "RandomForestRegressor(n_estimators=150, random_state=42)"),
        "mlp_regressor": ("Neural Network (MLP)", "MLPRegressor(hidden_layer_sizes=(64,), early_stopping=True, max_iter=250, random_state=42)"),
    },
}


def _is_identifier(data, column):
    name = str(column).strip().casefold().replace("_", " ")
    id_name = name in {"id", "email no.", "email no", "row number", "record number"} or name.endswith((" id", " no.", " no", " row number", " record number"))
    return id_name and data[column].nunique(dropna=True) / max(len(data), 1) >= 0.9


def validate_plan(plan, data):
    task = str(plan.get("task", "")).casefold()
    target = plan.get("target")
    if task not in MODEL_IDS or target not in data.columns:
        raise ValueError("The AI plan did not choose a valid task and target column.")

    values = data[target].dropna()
    if values.nunique() < 2 or (task == "regression" and not pd.api.types.is_numeric_dtype(values)):
        raise ValueError("The AI-selected target is not usable for the selected prediction task.")

    model_ids = plan.get("models")
    if not isinstance(model_ids, list):
        raise ValueError("The AI plan did not include a model list.")
    model_ids = list(dict.fromkeys(model_ids))
    if not model_ids or len(model_ids) > 3 or any(model not in MODEL_IDS[task] for model in model_ids):
        raise ValueError("The AI selected unsupported models. Analyze the dataset again.")
    if any(model.startswith("mlp_") for model in model_ids) and len(str(plan.get("neural_network_reason", "")).strip()) < 20:
        raise ValueError("A neural network requires a clear reason in the AI plan.")

    excluded = plan.get("excluded_features", [])
    if not isinstance(excluded, list):
        excluded = []
    excluded = [
        column for column in dict.fromkeys(excluded)
        if column in data.columns and column != target
        and (data[column].nunique(dropna=True) <= 1 or _is_identifier(data, column))
    ]
    if len(data.columns) - len(excluded) <= 1:
        raise ValueError("The AI plan excluded every feature column.")

    return {
        "task": task,
        "target": target,
        "models": model_ids,
        "excluded_features": excluded,
        "reason": str(plan.get("reason", "The AI selected models based on the dataset profile.")),
        "neural_network_reason": str(plan.get("neural_network_reason", "Not recommended for this dataset.")),
    }


def create_plan(data, api_key, model_name):
    names = list(data.columns)
    semantic_names = {"target", "label", "class", "prediction", "outcome", "result", "is_spam", "spam"}
    target_priority = ("prediction", "label", "outcome", "target", "class", "result", "is_spam", "spam")
    target_hint = next(
        (
            column for name in target_priority
            for column in names
            if str(column).strip().casefold() == name and data[column].dropna().nunique() > 1
        ),
        None,
    )
    candidate_names = [
        column for column in names
        if str(column).strip().casefold() in semantic_names
    ]
    candidate_names += names[-40:]
    candidate_names += [
        column for column in names
        if pd.api.types.is_object_dtype(data[column]) or pd.api.types.is_bool_dtype(data[column])
    ][:30]
    candidate_names += [
        column for column in names
        if any(token in str(column).casefold() for token in ("_id", " id", " no.", "number"))
    ][:20]
    if len(names) <= 100:
        candidate_names += names
    candidate_names = list(dict.fromkeys(candidate_names))[:100]
    candidates = [
        {
            "name": str(column),
            "type": str(data[column].dtype),
            "distinct": int(data[column].nunique(dropna=True)),
            "missing": int(data[column].isna().sum()),
        }
        for column in candidate_names
    ]
    profile = {
        "rows": len(data),
        "columns": len(names),
        "numeric_column_count": int(sum(pd.api.types.is_numeric_dtype(data[column]) for column in names)),
        "categorical_column_count": int(sum(not pd.api.types.is_numeric_dtype(data[column]) for column in names)),
        "missing_cells": int(data.isna().sum().sum()),
        "target_hint": None if target_hint is None else str(target_hint),
        "candidate_columns": candidates,
    }
    response = Groq(api_key=api_key).chat.completions.create(
        model=model_name,
        reasoning_effort="low",
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You configure supervised machine learning for ordinary tabular CSV files. "
                    "Return one JSON object with task (classification or regression), target (exact column name), "
                    "models (one to three IDs), excluded_features (IDs or constant columns), reason, and "
                    "neural_network_reason. Available classification IDs: logistic_regression, linear_svm, "
                    "random_forest_classifier, mlp_classifier. Available regression IDs: linear_regression, "
                    "random_forest_regressor, mlp_regressor. Prefer classical models for routine CSV data. "
                    "Do not recommend an MLP unless this dataset has a specific, defensible reason; say why. "
                    "Choose the target only from candidate_columns and only if it has multiple values. "
                    "If target_hint is present, treat it as the intended label and choose it. "
                    "Do not mistake word-count feature names such as target, class, or result for labels "
                    "when a separate Prediction column is present. Exclude an ID only when its name clearly "
                    "identifies a row and it is near-unique. Do not exclude ordinary word-frequency columns "
                    "named number or numbers. "
                    "Never invent columns or model IDs. The schema contains no raw dataset rows."
                ),
            },
            {"role": "user", "content": json.dumps(profile, ensure_ascii=False)},
        ],
        temperature=0.1,
        max_completion_tokens=1500,
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The AI returned an empty model plan.")
    plan = validate_plan(json.loads(content), data)
    if target_hint is not None and plan["target"] != target_hint:
        raise ValueError(f"AI selected `{plan['target']}` instead of the likely target `{target_hint}`. Reanalyze the CSV.")
    return plan


def generate_code(plan):
    task = plan["task"]
    models = MODEL_IDS[task]
    selected_models = [
        f"    {models[model][0]!r}: {models[model][1]}," for model in plan["models"]
    ]
    model_imports = {
        "classification": "from sklearn.ensemble import RandomForestClassifier\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.neural_network import MLPClassifier\nfrom sklearn.svm import LinearSVC",
        "regression": "from sklearn.ensemble import RandomForestRegressor\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn.neural_network import MLPRegressor",
    }
    metric_code = (
        "from sklearn.metrics import accuracy_score, f1_score"
        if task == "classification"
        else "from sklearn.metrics import mean_absolute_error, mean_squared_error"
    )
    score_code = (
        "    print(name, {'accuracy': accuracy_score(y_test, predicted), 'weighted_f1': f1_score(y_test, predicted, average='weighted', zero_division=0)})"
        if task == "classification"
        else "    print(name, {'mae': mean_absolute_error(y_test, predicted), 'rmse': mean_squared_error(y_test, predicted) ** 0.5})"
    )
    split_code = (
        "counts = y.value_counts()\ntest_rows = max(1, int(len(y) * 0.2))\nstratify = y if counts.min() >= 2 and test_rows >= len(counts) else None\n"
        if task == "classification"
        else "stratify = None\n"
    )
    return f'''# Generated from the validated AI plan. Install the root requirements first.
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
{model_imports[task]}
{metric_code}
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV_PATH = "your_dataset.csv"
TARGET = {plan["target"]!r}
EXCLUDED_FEATURES = {plan["excluded_features"]!r}

data = pd.read_csv(CSV_PATH)
data = data.dropna(subset=[TARGET])
X = data.drop(columns=[TARGET, *EXCLUDED_FEATURES], errors="ignore")
y = data[TARGET]
numeric = X.select_dtypes(include="number").columns.tolist()
categorical = X.select_dtypes(exclude="number").columns.tolist()
transformers = []
if numeric:
    transformers.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
if categorical:
    transformers.append(("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical))
prepare = ColumnTransformer(transformers=transformers)
{split_code}X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)
models = {{
{chr(10).join(selected_models)}
}}
for name, estimator in models.items():
    pipeline = Pipeline([("prepare", prepare), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
{score_code}
'''
