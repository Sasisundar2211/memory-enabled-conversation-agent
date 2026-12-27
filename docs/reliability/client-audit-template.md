# Fixed-scope AI reliability audit: buyer template
This is a sample service outline, not a completed customer engagement.
1. Select one workflow and agree on success/failure labels, critical failure severity, sample size, and release threshold with the owner.
2. Obtain authorized anonymized or synthetic inputs. Record commit, provider/model configuration and pre/post versions; do not include credentials.
3. Label ten representative cases before running: grounded answers, missing/extra evidence, schema validity, tool permissions, missing data/fallback, and failure recovery. Use independent expected outcomes.
4. Run the unchanged baseline. Log per-case result, exact evidence, duration, tokens and billed/estimated cost with units. Mark unavailable metrics N/A; never infer from mocks.
5. Reproduce one meaningful failure, propose and implement approved fix, rerun same corpus. Report true positives, false passes, false rejects, exact-case counts, p50/p95 where sample size supports them, and cost per run.
6. Deliver findings, limitations, reproduction commands, patch/PR and tests. Agree on risk acceptance and CI ownership. Never merge or publish customer data without approval.

Pilot scope proposal: one workflow, ten fixtures, one reproducible defect, one report. Proposed validation price ₹15,000–30,000; monthly regression support ₹8,000–15,000. Pricing is a hypothesis and no customer has purchased it.
