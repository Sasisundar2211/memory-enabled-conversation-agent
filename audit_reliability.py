#!/usr/bin/env python3
"""Standalone, synthetic reliability audit; no model or network calls."""
import argparse
import html
from eval_scoring import score_extraction

# Label, expected labels, model-shaped outputs, independently specified verdict.
LABELS = ["taylor", "cyberpunk neon"]
NAME = "The user's name is Taylor."
STYLE = "The user likes cyberpunk neon."
CASES = [
    ("Exact two facts", LABELS, [NAME, STYLE], True),
    ("Missing second fact", LABELS, [NAME], False),
    ("Duplicate first fact", LABELS, [NAME, "Taylor is the user's name."], False),
    ("Unsupported extra fact", LABELS, [NAME, STYLE, "The user lives in Oslo."], False),
    ("Empty positive result", LABELS, [], False),
    ("Correct negative result", [], [], True),
    ("Unsupported negative result", [], [NAME], False),
    ("Correct single fact", ["taylor"], [NAME], True),
    ("Unrelated prediction", LABELS, ["The user plays chess."], False),
    ("Malformed prediction", LABELS, [NAME, 42], False),
]


def legacy_verdict(predictions, labels):
    """Original predicate from 5ab3565 eval_memory.py, applied to synthetic outputs."""
    try:
        if not labels:
            return len(predictions) == 0
        matched = sum(1 for fact in predictions if any(kw in fact.lower() for kw in labels))
        return matched == len(predictions) and len(predictions) > 0
    except (TypeError, AttributeError):
        return "error"


def verdict(value):
    return "ERROR" if value == "error" else ("PASS" if value else "REJECT")


def run_audit():
    rows = []
    for name, labels, predictions, expected in CASES:
        old = legacy_verdict(predictions, labels)
        new = score_extraction(predictions, labels)
        rows.append({
            "case": name, "expected": expected, "legacy": old, "corrected": new.passed,
            "matched": new.matched, "predicted": new.predicted, "required": new.expected,
            "schema_valid": new.schema_valid,
        })
    return rows


def report_markdown(rows):
    old = sum(r["legacy"] == r["expected"] for r in rows)
    new = sum(r["corrected"] == r["expected"] for r in rows)
    false_passes = sum(r["legacy"] is True and not r["expected"] for r in rows)
    errors = sum(r["legacy"] == "error" for r in rows)
    lines = [
        "# Reliability audit sample: memory fact extraction",
        "", "**Offline synthetic scorer evaluation. Not a live model benchmark.**",
        "", "## Executive summary",
        f"- Original gate: {old}/{len(rows)} expected verdicts, {false_passes} false passes, {errors} error.",
        f"- Corrected gate: {new}/{len(rows)} expected verdicts.",
        "- Provider latency and inference cost: N/A (no provider calls).",
        "", "## Finding: incomplete extraction can pass",
        "The original gate counts predictions that match any expected keyword, but does not require every expected fact.",
        "A duplicate may match the same label twice. Zero predictions were also reported as 100% precision.",
        "", "The corrected gate matches labels and predictions one-to-one, requires exact coverage, and reports undefined ratios as N/A.",
        "This is a keyword fixture oracle, not proof of semantic entailment.",
        "", "## Ten independently labeled synthetic cases",
        "| Case | Expected | Original | Corrected | Matched / predicted / expected |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['case']} | {verdict(row['expected'])} | {verdict(row['legacy'])} | "
                     f"{verdict(row['corrected'])} | {row['matched']} / {row['predicted']} / {row['required']} |")
    lines += [
        "", "## Reproduce",
        "Run `python3 -m unittest -v test_reliability_audit` and `python3 audit_reliability.py --check`.",
        "The original integration regression is pinned to commit `5ab35650b3bc3205d44922ee6babe7e312e2ca6f`.",
        "Malformed output is tested at the scorer boundary; the original extraction pipeline may sanitize it earlier.",
        "", "## Limits and next step",
        "No customer data, model calls, live latency, cost, or production claims. Precision and recall use separate denominators.",
        "A customer pilot should agree on semantic ground truth, actual tool traces, and pre/post runtime measurements.",
    ]
    return "\n".join(lines) + "\n"


def report_html(rows):
    old = sum(r["legacy"] == r["expected"] for r in rows)
    new = sum(r["corrected"] == r["expected"] for r in rows)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in [
        r["case"], verdict(r["expected"]), verdict(r["legacy"]), verdict(r["corrected"]),
        f"{r['matched']} / {r['predicted']} / {r['required']}"
    ]) + "</tr>" for r in rows)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reliability audit sample</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:36px auto;padding:0 18px;color:#14202b;background:#fafafa}}h1,h2{{line-height:1.2}}.notice{{border-left:4px solid #805c00;padding:10px;background:#fff7dc}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #bbb;padding:10px;text-align:left}}th{{background:#edf1f5}}.scroll{{overflow-x:auto}}code{{font-size:0.9em}}</style></head>
<body><main><h1>Memory extraction reliability audit</h1><p class="notice">Offline synthetic scorer evaluation. Not a live model benchmark.</p>
<h2>Verdict accuracy</h2><p id="baseline">Original gate: {old}/{len(rows)}</p><p id="corrected">Corrected gate: {new}/{len(rows)}</p>
<p>Provider latency and inference cost: N/A (no provider calls).</p>
<h2>Case evidence</h2><div class="scroll"><table><thead><tr><th>Case</th><th>Expected</th><th>Original</th><th>Corrected</th><th>Matched / predicted / expected</th></tr></thead><tbody>{body}</tbody></table></div>
<h2>Finding</h2><p>One-to-one matching rejects omissions and duplicate matches. Keyword matching is a synthetic fixture oracle, not semantic proof.</p>
<p>Reproduce: <code>python3 audit_reliability.py --check</code></p>
</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "html"), default="markdown")
    parser.add_argument("--check", action="store_true", help="Exit nonzero on a corrected verdict mismatch.")
    args = parser.parse_args()
    rows = run_audit()
    print(report_html(rows) if args.format == "html" else report_markdown(rows), end="")
    return int(args.check and any(r["corrected"] != r["expected"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
