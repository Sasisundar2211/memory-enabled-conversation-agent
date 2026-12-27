"""Optional local browser check for the generated report (requires Playwright)."""
from pathlib import Path
import subprocess
import sys
import tempfile
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    report = Path(tmp) / "report.html"
    report.write_text(subprocess.check_output(
        [sys.executable, str(root / "audit_reliability.py"), "--format", "html", "--check"],
        text=True, cwd=root), encoding="utf-8")
    with sync_playwright() as p:
        import os
        executable = os.environ.get("CHROMIUM_PATH")
        browser = p.chromium.launch(**({"executable_path": executable} if executable else {}), headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors = []
        page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(report.as_uri())
        assert page.get_by_role("heading", name="Memory extraction reliability audit").is_visible()
        assert page.locator("#baseline").inner_text() == "Original gate: 7/10"
        assert page.locator("#corrected").inner_text() == "Corrected gate: 10/10"
        assert page.locator("tbody tr").count() == 10
        missing = page.get_by_role("row").filter(has_text="Missing second fact")
        assert missing.locator("td").all_inner_texts()[1:4] == ["REJECT", "PASS", "REJECT"]
        assert page.get_by_text("Provider latency and inference cost: N/A", exact=False).is_visible()
        page.reload()
        assert page.locator("tbody tr").count() == 10
        assert not errors, errors
        print("Browser: 10 visible case rows, totals 7/10 -> 10/10, missing-fact row verified, reload verified, 0 console/page errors.")
        if len(sys.argv) > 1:
            page.screenshot(path=sys.argv[1], full_page=True)
        browser.close()
