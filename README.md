# AutoML Studio

An AI-assisted, local web app for exploring CSV datasets, planning tabular machine-learning experiments, training baseline models, and comparing their results. This is the data-science-tool track of the term project.

## What it does

- Accepts a built-in fictional student-outcomes dataset or an uploaded CSV.
- Uses Groq AI to propose a supervised task, target column, identifier columns to exclude, and suitable models.
- Shows the proposed plan and generated, downloadable Python code for review.
- Trains supported models locally: logistic regression, linear SVM, random forest, and, when justified by the plan, scikit-learn's MLP neural network.
- Handles missing values, categorical encoding, and numeric scaling in the model pipelines.
- Displays model progress, an approximate remaining-time estimate, readable errors, and hold-out evaluation results.
- Offers test-set predictions for download and an optional AI explanation of aggregate results.

AI-generated plans are validated against the app's supported model registry. The app does not execute arbitrary AI-written code.

## Requirements

- Windows and Python 3.12
- A Groq API key for AI planning and result explanations
- Internet access for installing packages and making Groq requests

## Setup and run

From PowerShell, open the project root and create the local environment, install dependencies, and start AutoML Studio:

```powershell
.\setup.ps1
```

To start the app again after setup:

```powershell
.\.venv\Scripts\python.exe -m streamlit run tools/automl_studio/app.py
```

The local server address appears in the terminal, usually `http://localhost:8501`.

### Configure the Groq key

The app reads `GROQ_API_KEY` and `GROQ_MODEL` from the project-root `.env`. Create the file from the example and add your own key:

```powershell
Copy-Item .env.example .env
```

Then edit `.env` and replace the `GROQ_API_KEY` placeholder. The default model is `openai/gpt-oss-20b`. Never commit `.env` or paste API keys into source code. `ELEVENLABS_API_KEY` is not used by the AutoML app itself.

## Using the app

1. Choose the demo dataset or upload a CSV.
2. Review the dataset profile and AI-generated task, target, excluded columns, and model recommendations.
3. Inspect or download the generated Python script.
4. Select **Train AI-selected models** and watch progress and the ETA.
5. Compare the hold-out metrics and download predictions or the optional AI interpretation.

For an ordinary tabular dataset, the planner prefers classical models. It may recommend an MLP only when it can give a reason. Training stays local; the AI request contains column names and summary information such as data types, distinct counts, and missing counts, not the CSV's data rows. Uploaded files and trained models are not saved by the app.

## Project structure

```text
README.md                         # project setup and usage guide
setup.ps1                         # create environment, install packages, run app
requirements.txt                  # Python dependencies
tools/automl_studio/app.py        # Streamlit interface
tools/automl_studio/ai.py         # AI planning and interpretation
tools/automl_studio/ml.py         # validation, code generation, and model training
tools/automl_studio/sample_student_outcomes.csv
tests/                             # automated tests
docs/Research_Option_1.docx       # local research proposal; excluded from Git
demo/voiceover.txt                 # project demo narration draft
```

The root `.gitignore` excludes the virtual environment, `.env`, local research document folder, and generated demo media. The research proposal and course demo video are separate deliverables and are not part of the public source-code repository.
