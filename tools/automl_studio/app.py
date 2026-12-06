from pathlib import Path
import hashlib
import json
import os
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import AuthenticationError, Groq
from tools.automl_studio.ai import MODEL_IDS, create_plan, generate_code, validate_plan
from tools.automl_studio.ml import train_baselines


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

st.set_page_config(page_title="AutoML Studio", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def load_csv(file_bytes):
    import io

    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def load_demo_data():
    return pd.read_csv(Path(__file__).with_name("sample_student_outcomes.csv"))


def format_duration(seconds):
    seconds = max(0, round(seconds))
    return f"{seconds // 60}m {seconds % 60}s" if seconds >= 60 else f"{seconds}s"


def estimate_model_seconds(model_id, cells):
    history = st.session_state.get("automl_model_times", {}).get(model_id)
    if history and history["cells"]:
        return max(1, history["seconds"] * cells / history["cells"])
    weight = 8 if "random_forest" in model_id else 10 if model_id.startswith("mlp_") else 2
    return max(2, cells / 1_000_000 * weight)


st.title("AutoML Studio")
st.caption("Upload a tabular CSV. AI inspects its schema, chooses a target and suitable models, then trains them with visible progress.")

with st.sidebar:
    st.header("Dataset")
    source = st.radio("Choose a data source", ["Demo dataset", "Upload CSV"])
    uploaded_file = None
    if source == "Upload CSV":
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        st.caption("Uploaded files stay in this session. AI receives column names and summary statistics, not data rows.")

if source == "Demo dataset":
    data = load_demo_data()
    source_name = "Fictional student outcomes demo"
    data_signature = "demo-student-outcomes-v1"
elif uploaded_file is not None:
    try:
        file_bytes = uploaded_file.getvalue()
        data = load_csv(file_bytes)
        source_name = uploaded_file.name
        data_signature = hashlib.sha256(file_bytes).hexdigest()
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        st.error(f"Could not read this CSV: {error}")
        st.stop()
else:
    st.info("Choose the demo dataset or upload a CSV to get started.")
    st.stop()

if data.empty or len(data.columns) < 2:
    st.error("Your CSV needs at least one feature column and one target column.")
    st.stop()

st.subheader(source_name)
dataset_signature = f"{source}:{source_name}:{data_signature}"
if st.session_state.get("automl_dataset_signature") != dataset_signature:
    for key in ("automl_plan", "automl_plan_signature", "automl_results", "automl_predictions", "automl_best", "automl_task", "automl_errors", "automl_test_rows", "automl_explanation", "automl_result_signature"):
        st.session_state.pop(key, None)
    st.session_state["automl_dataset_signature"] = dataset_signature

if source == "Demo dataset":
    demo_plan = {
        "task": "classification",
        "target": "passed",
        "models": ["logistic_regression", "random_forest_classifier"],
        "excluded_features": [],
        "reason": "The demo has a binary outcome and ordinary tabular features, so classical baselines are a good fit.",
        "neural_network_reason": "Not recommended for this small, ordinary tabular demo.",
    }
    st.session_state["automl_plan"] = validate_plan(demo_plan, data)
    st.session_state["automl_plan_signature"] = dataset_signature
elif st.session_state.get("automl_plan_signature") != dataset_signature:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("The project .env file has no GROQ_API_KEY. Add it to the ignored project-root .env file, then restart AutoML Studio.")
        st.stop()
    with st.status("AI is inspecting the CSV schema…", expanded=True) as ai_status:
        st.write("Checking column types, distinct values, and missing values. Raw rows are not sent.")
        try:
            plan = create_plan(data, api_key, GROQ_MODEL)
            st.session_state["automl_plan"] = plan
            st.session_state["automl_plan_signature"] = dataset_signature
            ai_status.update(label="AI model plan is ready", state="complete")
        except AuthenticationError:
            ai_status.update(label="AI authentication failed", state="error")
            st.error("Groq rejected the key in the project .env. Replace GROQ_API_KEY there and restart the app.")
            st.stop()
        except Exception as error:
            ai_status.update(label="AI could not create a model plan", state="error")
            st.error(f"AI planning failed ({type(error).__name__}): {error}")
            st.stop()

plan = st.session_state["automl_plan"]
task_title = plan["task"].title()
target = plan["target"]
model_labels = [MODEL_IDS[plan["task"]][model][0] for model in plan["models"]]
run_signature = f"{dataset_signature}:{json.dumps(plan, sort_keys=True)}"
if st.session_state.get("automl_result_signature") != run_signature:
    for key in ("automl_results", "automl_predictions", "automl_best", "automl_task", "automl_errors", "automl_test_rows", "automl_explanation"):
        st.session_state.pop(key, None)

overview, details = st.columns([1.3, 1])
with overview:
    st.markdown("#### AI model plan")
    st.write(f"**Task:** {task_title} · **Target:** `{target}`")
    st.write(f"**Models:** {', '.join(model_labels)}")
    st.write(plan["reason"])
    if plan["excluded_features"]:
        st.caption("AI excluded likely identifiers: " + ", ".join(f"`{column}`" for column in plan["excluded_features"]))
    if any(model.startswith("mlp_") for model in plan["models"]):
        st.info("Neural network recommended: " + plan["neural_network_reason"])
    else:
        st.caption("Neural network: not selected; the AI recommends classical models for this CSV.")
with details:
    st.markdown("#### Dataset profile")
    st.metric("Rows", f"{len(data):,}")
    st.metric("Columns", f"{len(data.columns):,}")
    st.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")

with st.expander("Preview and generated runnable Python code"):
    st.markdown("**Validated AI plan (JSON)**")
    st.json(plan)
    preview_columns = list(data.columns[:8])
    if target not in preview_columns:
        preview_columns.append(target)
    st.caption(f"Showing {len(preview_columns)} of {len(data.columns):,} columns, including the AI-selected target.")
    st.dataframe(data.loc[:, preview_columns].head(10), width="stretch", hide_index=True)
    generated_code = generate_code(plan)
    st.code(generated_code, language="python")
    st.download_button("Download generated Python code", generated_code, file_name="automl_generated.py", mime="text/x-python")

st.markdown("#### Train the AI-selected models")
st.caption("The app runs a reproducible 80/20 holdout. First-run ETA is estimated from dataset size and adjusts using observed model times.")

if st.button("Train AI-selected models", type="primary", width="stretch"):
    cells = max(1, len(data) * (len(data.columns) - 1 - len(plan["excluded_features"])))
    progress = st.progress(0, text="Preparing the train/test split…")
    try:
        with st.status("Starting model training…", expanded=True) as training_status:
            st.write(f"Dataset: {len(data):,} rows × {len(data.columns):,} columns")

            def show_training_progress(event, index, total, name, model_id, elapsed=None):
                trained = index - 1
                remaining = sum(estimate_model_seconds(model, cells) for model in plan["models"][trained:])
                if event == "start":
                    progress.progress(trained / total, text=f"Training {name} ({index}/{total}) · estimated remaining {format_duration(remaining)}")
                    training_status.update(label=f"Training model {index} of {total}: {name}")
                    st.write(f"Started {name}; estimated time remaining: {format_duration(remaining)}")
                else:
                    if elapsed is not None:
                        times = st.session_state.setdefault("automl_model_times", {})
                        times[model_id] = {"seconds": elapsed, "cells": cells}
                    progress.progress(index / total, text=f"Finished {name} ({index}/{total})")
                    training_status.update(label=f"Finished model {index} of {total}: {name}")

            results, result_csv, best_name, errors, test_rows = train_baselines(
                data,
                target,
                task_title,
                model_ids=plan["models"],
                excluded_features=plan["excluded_features"],
                progress_callback=show_training_progress,
            )
            st.session_state["automl_results"] = results
            st.session_state["automl_predictions"] = result_csv
            st.session_state["automl_best"] = best_name
            st.session_state["automl_task"] = task_title
            st.session_state["automl_errors"] = errors
            st.session_state["automl_test_rows"] = test_rows
            st.session_state["automl_result_signature"] = run_signature
            progress.progress(1.0, text="Training complete")
            training_status.update(label="Training complete", state="complete")
    except Exception as error:
        progress.empty()
        st.error(f"Training failed ({type(error).__name__}): {error}")

if "automl_results" in st.session_state:
    results = st.session_state["automl_results"]
    st.markdown(f"#### Results · best model: {st.session_state['automl_best']}")
    st.dataframe(results, width="stretch", hide_index=True)
    score_column = "Weighted F1" if st.session_state["automl_task"] == "Classification" else "MAE"
    st.bar_chart(results.set_index("Model")[score_column])
    st.download_button(
        "Download best model's test predictions",
        st.session_state["automl_predictions"].to_csv(index=False).encode("utf-8"),
        file_name="automl_test_predictions.csv",
        mime="text/csv",
    )
    st.markdown("#### AI interpretation")
    st.caption(f"Groq model: {GROQ_MODEL}")
    if st.button("Explain these results with Groq AI"):
        if not os.getenv("GROQ_API_KEY"):
            st.error("No GROQ_API_KEY was found in the project .env file.")
        else:
            summary = {
                "task": st.session_state["automl_task"],
                "test_rows": st.session_state["automl_test_rows"],
                "metrics": results.to_dict(orient="records"),
                "best_model": st.session_state["automl_best"],
            }
            try:
                answer = Groq(api_key=os.environ["GROQ_API_KEY"]).chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[
                        {"role": "system", "content": "Explain these holdout results to a student in plain language. Compare the models, explain the metrics, and suggest one careful next step. Do not claim causation or deployment readiness."},
                        {"role": "user", "content": json.dumps(summary)},
                    ],
                    temperature=0.2,
                    max_completion_tokens=350,
                )
                st.session_state["automl_explanation"] = answer.choices[0].message.content
            except AuthenticationError:
                st.error("Groq rejected the project .env key. Replace GROQ_API_KEY there and restart the app.")
            except Exception as error:
                st.error(f"Groq request failed ({type(error).__name__}): {error}")
    if st.session_state.get("automl_explanation"):
        st.markdown(st.session_state["automl_explanation"])
    for error in st.session_state.get("automl_errors", []):
        st.warning(error)
