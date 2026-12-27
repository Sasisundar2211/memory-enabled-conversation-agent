# Repository engineering workflow

Use the approved one-page PRD and small, ordered stories. For the reliability audit see docs/reliability/PRD.md and scripts/ralph/prd.json. Add failing regression tests before changing behavior, then implement the smallest fix. Keep append-only progress in scripts/ralph/progress.txt; mark stories passed only with command evidence. Never mark UI/report stories complete without a real browser check.

Use an isolated feature branch/worktree. Run:
- python3 -m unittest -v
- python3 eval_memory.py
- python3 audit_reliability.py --check
- python3 -m compileall -q agent.py eval_memory.py eval_scoring.py audit_reliability.py scripts/verify_audit_browser.py
- python3 scripts/verify_audit_browser.py (requires Playwright and Chromium)

Offline tests use synthetic inputs and fake providers. Do not infer live model accuracy, latency, inference cost, provider failover or customer outcomes. Never require or commit secrets for tests. Review the exact candidate diff against the PRD, open a draft PR, verify CI, and leave merging to the owner. No automatic production changes or unsolicited outreach.
