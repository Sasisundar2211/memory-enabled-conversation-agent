# Reliability audit sample: memory fact extraction

**Offline synthetic scorer evaluation. Not a live model benchmark.**

## Executive summary
- Original gate: 7/10 expected verdicts, 2 false passes, 1 error.
- Corrected gate: 10/10 expected verdicts.
- Provider latency and inference cost: N/A (no provider calls).

## Finding: incomplete extraction can pass
The original gate counts predictions that match any expected keyword, but does not require every expected fact.
A duplicate may match the same label twice. Zero predictions were also reported as 100% precision.

The corrected gate matches labels and predictions one-to-one, requires exact coverage, and reports undefined ratios as N/A.
This is a keyword fixture oracle, not proof of semantic entailment.

## Ten independently labeled synthetic cases
| Case | Expected | Original | Corrected | Matched / predicted / expected |
|---|---|---|---|---|
| Exact two facts | PASS | PASS | PASS | 2 / 2 / 2 |
| Missing second fact | REJECT | PASS | REJECT | 1 / 1 / 2 |
| Duplicate first fact | REJECT | PASS | REJECT | 1 / 2 / 2 |
| Unsupported extra fact | REJECT | REJECT | REJECT | 2 / 3 / 2 |
| Empty positive result | REJECT | REJECT | REJECT | 0 / 0 / 2 |
| Correct negative result | PASS | PASS | PASS | 0 / 0 / 0 |
| Unsupported negative result | REJECT | REJECT | REJECT | 0 / 1 / 0 |
| Correct single fact | PASS | PASS | PASS | 1 / 1 / 1 |
| Unrelated prediction | REJECT | REJECT | REJECT | 0 / 1 / 2 |
| Malformed prediction | REJECT | ERROR | REJECT | 1 / 2 / 2 |

## Reproduce
Run `python3 -m unittest -v test_reliability_audit` and `python3 audit_reliability.py --check`.
The original integration regression is pinned to commit `5ab35650b3bc3205d44922ee6babe7e312e2ca6f`.
Malformed output is tested at the scorer boundary; the original extraction pipeline may sanitize it earlier.

## Limits and next step
No customer data, model calls, live latency, cost, or production claims. Precision and recall use separate denominators.
A customer pilot should agree on semantic ground truth, actual tool traces, and pre/post runtime measurements.
