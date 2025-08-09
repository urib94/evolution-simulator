#!/usr/bin/env python
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import subprocess


ROOT = Path(__file__).resolve().parents[1]


async def run_web_server() -> subprocess.Popen:
    env = os.environ.copy()
    # Use Python from .venv if available
    py = str((ROOT / ".venv313" / "Scripts" / "python.exe").resolve())
    if not Path(py).exists():
        py = sys.executable
    p = subprocess.Popen([py, "-m", "web.server", "--port", "8765", "--seed", "1", "--entity-count", "500", "--eco"], cwd=str(ROOT))
    await asyncio.sleep(2.5)
    return p


async def playwright_screenshot(url: str, out_png: Path) -> int:
    """Take a screenshot using Python Playwright; install on demand."""
    try:
        import playwright  # type: ignore
        from playwright.async_api import async_playwright  # type: ignore
    except Exception:
        # Install python playwright and chromium
        subprocess.check_call([sys.executable, "-m", "pip", "install", "playwright==1.48.0"], cwd=str(ROOT))
        subprocess.check_call([sys.executable, "-m", "playwright", "install", "chromium"], cwd=str(ROOT))
        from playwright.async_api import async_playwright  # type: ignore

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context()
        page = await ctx.new_page()
        await page.goto(url)
        await page.wait_for_selector('#hud')
        out_png.parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(out_png))
        await browser.close()
    return 0


async def main() -> int:
    srv = await run_web_server()
    try:
        out = ROOT / "artifacts" / "shot-3d.png"
        code = await playwright_screenshot("http://127.0.0.1:8765/3d", out)
        print(f"Saved screenshot: {out} (code={code})")
        return code
    finally:
        srv.terminate()
        srv.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))


