"""Regression tests against the existing public evaluator; synthetic providers only."""
import unittest
from unittest.mock import patch
import eval_memory

class ExtractionIntegrationTests(unittest.TestCase):
    def test_missing_fact_fails_exact_case(self):
        original = eval_memory._offline_eval_llm
        def partial(messages):
            prompt = messages[-1]["content"]
            if "JSON array" in prompt and "My name is Taylor" in prompt:
                return '["The user\'s name is Taylor."]'
            return original(messages)
        with patch.object(eval_memory, "_offline_eval_llm", partial):
            metrics = eval_memory.run_evaluation()["metrics"]
        precision = next(row for row in metrics if row[0] == "Fact Extraction Precision")
        self.assertTrue(precision[1].startswith("4/5"), precision)

    def test_no_predictions_precision_not_defined(self):
        original = eval_memory._offline_eval_llm
        def empty(messages):
            if "JSON array" in messages[-1]["content"]:
                return "[]"
            return original(messages)
        with patch.object(eval_memory, "_offline_eval_llm", empty):
            metrics = eval_memory.run_evaluation()["metrics"]
        precision = next(row for row in metrics if row[0] == "Fact Extraction Precision")
        self.assertEqual(precision[2], "N/A")

if __name__ == "__main__":
    unittest.main()
