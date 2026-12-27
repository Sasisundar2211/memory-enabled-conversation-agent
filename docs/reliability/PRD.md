# Reliability audit v1: memory extraction evaluator
**Customer:** early-stage AI teams that need evidence before releasing an agent.
**Goal:** give a buyer one reproducible audit showing which failure escapes an existing gate and how the corrected gate behaves. Start with this repository's extraction evaluator, not a general-purpose dashboard.
**Scope:** standard-library Python; ten synthetic, manually labeled extraction fixtures; one-to-one expected-fact matching; exact-case pass count, precision and recall with undefined ratios reported as N/A. Reuse the corrected scorer in the existing 20-scenario evaluator. Export a reproducible Markdown/HTML report (sample, not a live audit) and a reusable client audit template. No credentials, network calls, customer data or model-cost claims.
**Acceptance:**
1. Existing evaluation incorrectly passes a two-fact fixture with only one returned fact; a regression test demonstrates the failure before implementation. Zero predictions must not report 100% precision.
2. All ten synthetic cases produce independently specified verdicts, including missing, duplicate, excess, malformed and empty predictions. The baseline verdicts preserve the original rule for comparison.
3. Correct matching is one-to-one even with ambiguous aliases; a single prediction cannot count twice. Exact-case pass requires no missing or extra predictions; precision and recall use distinct denominators.
4. Existing 25 unit tests and 20 offline scenarios still run; new tests cover scoring and report output. Offline results are not live model quality. No live cost, latency or provider claims.
5. Command emits Markdown/HTML; real browser opens generated HTML, shows ten case rows, baseline and corrected totals, and no unexpected console errors.
6. Add read-only CI on pull requests, diff audit against this PRD, and draft PR from isolated branch. No merge, prod changes, new dashboard, or outreach.
**Out of scope:** automatic vendor failover, full semantic entailment, multi-tenant dashboard, live evaluation, customer integration or compliance certification.
**Success:** reproducible evidence with exact denominators and honest limitations; use it for an approval-first service pitch.
