import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from tools.automl_studio.ai import create_plan, generate_code, validate_plan
from tools.automl_studio.ml import get_valid_targets, train_baselines


class AutoMLWorkflowTests(unittest.TestCase):
    @patch("tools.automl_studio.ai.Groq")
    def test_ai_plan_uses_json_and_only_sends_schema(self, groq_client):
        data = pd.DataFrame({"private_value": ["A", "B"] * 10, "target": [0, 1] * 10})
        response = Mock()
        response.choices = [Mock(message=Mock(content='{"task":"classification","target":"target","models":["logistic_regression"],"excluded_features":[],"reason":"Binary target suits linear classification."}'))]
        groq_client.return_value.chat.completions.create.return_value = response

        plan = create_plan(data, "test-key", "test-model")

        request = groq_client.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertNotIn('"A"', request["messages"][1]["content"])
        self.assertIn('"target_hint": "target"', request["messages"][1]["content"])
        self.assertEqual(plan["target"], "target")

    @patch("tools.automl_studio.ai.Groq")
    def test_ai_cannot_ignore_a_clear_prediction_target(self, groq_client):
        data = pd.DataFrame({"target": [0, 1] * 10, "Prediction": [1, 0] * 10})
        response = Mock()
        response.choices = [Mock(message=Mock(content='{"task":"classification","target":"target","models":["logistic_regression"],"excluded_features":[],"reason":"Binary target suits linear classification."}'))]
        groq_client.return_value.chat.completions.create.return_value = response

        with self.assertRaisesRegex(ValueError, "likely target `Prediction`"):
            create_plan(data, "test-key", "test-model")

    def test_ai_plan_is_validated_and_generates_runnable_code(self):
        data = pd.DataFrame({"record_id": range(20), "hours": range(20), "passed": [0, 1] * 10})
        plan = validate_plan(
            {
                "task": "classification",
                "target": "passed",
                "models": ["logistic_regression", "linear_svm"],
                "excluded_features": ["record_id"],
                "reason": "The target is binary, so standard linear classifiers fit the task.",
            },
            data,
        )

        code = generate_code(plan)
        compile(code, "automl_generated.py", "exec")
        self.assertIn("TARGET = 'passed'", code)
        self.assertIn("EXCLUDED_FEATURES = ['record_id']", code)
        self.assertIn("LinearSVC", code)

    def test_ai_plan_requires_a_reason_to_select_a_neural_network(self):
        data = pd.DataFrame({"x": range(20), "target": [0, 1] * 10})

        with self.assertRaisesRegex(ValueError, "clear reason"):
            validate_plan({"task": "classification", "target": "target", "models": ["mlp_classifier"]}, data)

    def test_only_near_unique_identifier_columns_are_excluded(self):
        data = pd.DataFrame(
            {
                "Email No.": range(20),
                "number": [i % 3 for i in range(20)],
                "numbers": [i % 2 for i in range(20)],
                "Prediction": [0, 1] * 10,
            }
        )
        plan = validate_plan(
            {
                "task": "classification",
                "target": "Prediction",
                "models": ["logistic_regression"],
                "excluded_features": ["Email No.", "number", "numbers"],
            },
            data,
        )

        self.assertEqual(plan["excluded_features"], ["Email No."])

    def test_complete_binary_numeric_column_is_a_valid_target(self):
        data = pd.DataFrame({"Email No.": range(12), "Prediction": [0, 1] * 6})

        self.assertEqual(get_valid_targets(data), ["Prediction"])

    def test_bundled_demo_csv_trains(self):
        data_path = Path(__file__).parents[1] / "tools" / "automl_studio" / "sample_student_outcomes.csv"
        data = pd.read_csv(data_path)

        results, predictions, best, errors, test_rows = train_baselines(data, "passed", "Classification")

        self.assertEqual(len(results), 2)
        self.assertEqual(len(predictions), test_rows)
        self.assertIn(best, set(results["Model"]))
        self.assertEqual(errors, [])

    def test_classification_handles_mixed_features_and_missing_values(self):
        data = pd.DataFrame(
            {
                "hours": [float(i % 8) if i != 3 else None for i in range(40)],
                "group": ["A" if i % 2 else "B" for i in range(40)],
                "passed": ["Yes" if i % 4 else "No" for i in range(40)],
            }
        )

        progress = []
        results, predictions, best, errors, test_rows = train_baselines(
            data,
            "passed",
            "Classification",
            progress_callback=lambda event, index, total, name, model_id, *elapsed: progress.append((event, index, name)),
        )

        self.assertEqual(set(results["Model"]), {"Logistic Regression", "Random Forest"})
        self.assertIn("Weighted F1", results)
        self.assertIn(best, set(results["Model"]))
        self.assertEqual(len(predictions), test_rows)
        self.assertEqual(errors, [])
        self.assertEqual([event[0] for event in progress], ["start", "done", "start", "done"])

    def test_regression_trains_and_returns_numeric_metrics(self):
        data = pd.DataFrame(
            {
                "hours": list(range(40)),
                "category": ["A" if i % 2 else "B" for i in range(40)],
                "score": [float(i * 2 + 1) for i in range(40)],
            }
        )

        results, predictions, best, errors, test_rows = train_baselines(data, "score", "Regression")

        self.assertEqual(set(results["Model"]), {"Linear Regression", "Random Forest"})
        self.assertIn("MAE", results)
        self.assertIn(best, set(results["Model"]))
        self.assertEqual(len(predictions), test_rows)
        self.assertTrue((results["MAE"] >= 0).all())
        self.assertEqual(errors, [])

    def test_rejects_non_numeric_regression_target(self):
        data = pd.DataFrame({"feature": range(12), "target": ["low", "high"] * 6})

        with self.assertRaisesRegex(ValueError, "numeric target"):
            train_baselines(data, "target", "Regression")

    def test_rejects_dataset_too_small_after_target_cleanup(self):
        data = pd.DataFrame({"feature": range(12), "target": ["A"] * 9 + [None] * 3})

        with self.assertRaisesRegex(ValueError, "At least 10 rows"):
            train_baselines(data, "target", "Classification")


if __name__ == "__main__":
    unittest.main()
