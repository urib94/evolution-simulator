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
    # Lazy install if playwright missing
    try:
        r = subprocess.run(["npx", "playwright", "--version"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError()
    except Exception:
        subprocess.check_call(["npm", "init", "-y"], cwd=str(ROOT))
        subprocess.check_call(["npm", "install", "-D", "@playwright/test@1.48.2"], cwd=str(ROOT))
        subprocess.check_call(["npx", "playwright", "install", "--with-deps", "chromium"], cwd=str(ROOT))
    script = f"""
      const {{ test, expect, chromium }} = require('@playwright/test');
      (async () => {{
        const browser = await chromium.launch({{ headless: true }});
        const ctx = await browser.newContext();
        const page = await ctx.newPage();
        await page.goto('{url}');
        await page.waitForSelector('#hud');
        await page.screenshot({{ path: '{str(out_png).replace('\\','/')}', fullPage: false }});
        await browser.close();
      }})().catch(e => {{ console.error(e); process.exit(1); }});
    """
    tmp = ROOT / "artifacts"
    tmp.mkdir(parents=True, exist_ok=True)
    jspath = tmp / "shot.js"
    jspath.write_text(script, encoding="utf-8")
    return subprocess.call(["node", str(jspath)], cwd=str(ROOT))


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


