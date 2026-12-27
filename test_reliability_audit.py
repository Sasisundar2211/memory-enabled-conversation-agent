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

class ScorerContractTests(unittest.TestCase):
    def test_ten_fixtures_match_independent_verdicts(self):
        from audit_reliability import run_audit
        rows = run_audit()
        self.assertEqual(len(rows), 10)
        self.assertEqual(sum(r["legacy"] == r["expected"] for r in rows), 7)
        self.assertTrue(all(r["corrected"] == r["expected"] for r in rows))

    def test_ambiguous_match_uses_maximum_matching(self):
        from eval_scoring import score_extraction
        # First prediction could match either label; the second only "alpha".
        self.assertTrue(score_extraction(["alpha beta", "alpha"], ["alpha", "beta"]).passed)
        self.assertFalse(score_extraction(["alpha beta"], ["alpha", "beta"]).passed)

    def test_identical_combined_predictions_cannot_count_twice(self):
        from eval_scoring import score_extraction
        result = score_extraction(["alpha beta", " Alpha Beta "], ["alpha", "beta"])
        self.assertFalse(result.passed)
        self.assertEqual(result.matched, 1)

    def test_precision_and_recall_have_distinct_denominators(self):
        from eval_scoring import score_extraction
        score = score_extraction(["alpha"], ["alpha", "beta"])
        self.assertEqual(score.precision, 1)
        self.assertEqual(score.recall, 0.5)
        self.assertFalse(score.passed)
        self.assertIsNone(score_extraction([], ["alpha"]).precision)
        self.assertIsNone(score_extraction([], []).recall)

    def test_schema_rejects_invalid_even_for_negative_case(self):
        from eval_scoring import score_extraction
        for value in (None, "", {}, [None], [""]):
            with self.subTest(value=value):
                self.assertFalse(score_extraction(value, []).passed)

    def test_actual_cli_outputs_both_formats(self):
        import subprocess, sys
        md = subprocess.run([sys.executable, "audit_reliability.py", "--check"],
                            capture_output=True, text=True, check=True).stdout
        self.assertIn("Original gate: 7/10", md)
        self.assertIn("Corrected gate: 10/10", md)
        self.assertIn("N/A (no provider calls)", md)
        html = subprocess.run([sys.executable, "audit_reliability.py", "--format", "html", "--check"],
                              capture_output=True, text=True, check=True).stdout
        self.assertEqual(html.count("<tr>"), 11)
        self.assertIn("Corrected gate: 10/10", html)

if __name__ == "__main__":
    unittest.main()
