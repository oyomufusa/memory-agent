"""Playwright 界面截图检查：自动打开各页面截图，代替肉眼点。
用法：先启动 uvicorn，再 python scripts/ui_shot.py（需 pip install playwright
并 playwright install chromium）。截图存到 shots/。
"""
import os
import sys

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sys.exit("先装 playwright: pip install playwright && playwright install chromium")

PAGES = ["home", "chat", "docs", "tasks", "review", "settings"]
os.makedirs("shots", exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.goto("http://127.0.0.1:8000")
    page.wait_for_timeout(800)
    for name in PAGES:
        page.evaluate(f"showPage('{name}')")
        page.wait_for_timeout(600)
        page.screenshot(path=f"shots/{name}.png")
        print("✓", name)
    browser.close()
