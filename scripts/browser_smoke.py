"""Browser smoke harness for the Chainlit UI (Playwright, baseline-diff).

One run audits desktop + mobile viewports, captures console errors and
normalized body-text hashes, and diffs against a committed baseline JSON so
UI regressions surface without eyeballing screenshots.

Usage:
    uv sync --group smoke && uv run playwright install chromium
    uv run --group smoke python scripts/browser_smoke.py [--url http://localhost:8000]

Exit codes: 0 clean (or clean vs baseline) · 2 console errors present ·
1 hard failure (page unreachable / blank / regression flagged).
"""

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASELINE_PATH = Path(__file__).resolve().parent / "smoke_baseline.json"
DESKTOP = {"name": "desktop", "width": 1280, "height": 800}
MOBILE = {"name": "mobile", "width": 390, "height": 844}
SETTLE_SECONDS = 4  # Chainlit websocket boot; domcontentloaded alone is too early


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def text_hash(text: str) -> str:
    normalized = normalize_text(text)
    return hashlib.sha256(normalized.encode()).hexdigest()[:16] if normalized else ""


def audit_viewport(page, url: str, viewport: dict) -> dict:
    console_errors: list = []
    page_errors: list = []
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text)
        if msg.type == "error"
        else None,
    )
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))

    page.set_viewport_size({"width": viewport["width"], "height": viewport["height"]})
    response = page.goto(url, wait_until="domcontentloaded", timeout=30000)
    time.sleep(SETTLE_SECONDS)

    title = page.title() or ""
    body_text = ""
    overflow = False
    screenshot = f"screenshots/smoke_{viewport['name']}.png"
    try:
        body_text = page.evaluate("document.body ? document.body.innerText : ''")
        overflow = page.evaluate(
            "document.documentElement.scrollWidth > document.documentElement.clientWidth"
        )
        page.screenshot(path=screenshot, full_page=False)
    except Exception as exc:  # page may have crashed mid-eval
        page_errors.append(f"evaluation failed: {exc}")

    status = response.status if response else None
    return {
        "viewport": viewport["name"],
        "status": status,
        "title": title,
        "text_hash": text_hash(body_text),
        "text_length": len(normalize_text(body_text)),
        "horizontal_overflow": bool(overflow),
        "console_errors": console_errors,
        "page_errors": page_errors,
        "screenshot": screenshot,
    }


def verdict_for(run: dict) -> list:
    """Hard problems visible from a single viewport's capture."""
    problems: list = []
    if run["status"] != 200:
        problems.append(f"[{run['viewport']}] HTTP status {run['status']}")
    if run["text_length"] < 20:
        problems.append(f"[{run['viewport']}] blank/near-blank body text")
    if run["console_errors"] or run["page_errors"]:
        problems.append(f"[{run['viewport']}] console/page errors present")
    return problems


def diff_against_baseline(runs: list, baseline: dict) -> list:
    """Regressions relative to a previously committed green run."""
    regressions: list = []
    base_by_vp = {r["viewport"]: r for r in baseline.get("runs", [])}
    for run in runs:
        base = base_by_vp.get(run["viewport"])
        if not base:
            continue
        if (
            base.get("text_hash")
            and run["text_hash"]
            and base["text_hash"] != run["text_hash"]
            and run["text_length"] < base["text_length"] * 0.5
        ):
            regressions.append(f"[{run['viewport']}] body text collapsed vs baseline")
        new_errors = [
            e for e in run["console_errors"] + run["page_errors"]
            if e not in base.get("console_errors", [])
        ]
        if new_errors:
            regressions.append(f"[{run['viewport']}] new console errors: {new_errors[:3]}")
    return regressions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--update-baseline", action="store_true",
                        help="Overwrite the committed baseline with this run")
    args = parser.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed. Run:")
        print("  uv sync --group smoke && uv run playwright install chromium")
        return 1

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "url": args.url,
        "runs": [],
    }
    exit_code = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for viewport in (DESKTOP, MOBILE):
            context = browser.new_context(
                viewport={"width": viewport["width"], "height": viewport["height"]}
            )
            page = context.new_page()
            try:
                report["runs"].append(audit_viewport(page, args.url, viewport))
            except Exception as exc:
                report["runs"].append({
                    "viewport": viewport["name"],
                    "status": None,
                    "title": "",
                    "text_hash": "",
                    "text_length": 0,
                    "horizontal_overflow": False,
                    "console_errors": [],
                    "page_errors": [f"navigation failed: {exc}"],
                    "screenshot": None,
                })
            finally:
                context.close()
        browser.close()

    problems: list = []
    for run in report["runs"]:
        problems.extend(verdict_for(run))

    if BASELINE_PATH.exists() and not args.update_baseline:
        baseline = json.loads(BASELINE_PATH.read_text())
        problems.extend(diff_against_baseline(report["runs"], baseline))
    elif args.update_baseline:
        BASELINE_PATH.write_text(json.dumps(report, indent=2))
        print(f"Baseline updated: {BASELINE_PATH}")

    print(json.dumps(report, indent=2))
    if problems:
        exit_code = 1
        print("\nSMOKE FAILURES:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("\nSmoke verdict: CLEAN")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
