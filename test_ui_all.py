"""界面全功能自测：真实浏览器点击走完主要流程，逐项 PASS/FAIL。

用法：/tmp/venv-web/bin/python test_ui_all.py
需要 /tmp/pdftest/paper.pdf（InternVideo2 论文，与用户实际文件一致）。
不调用模型接口（翻译/聊天回复/生成图谱只验按钮存在，不点）。
"""
import os
import shutil
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
DB_DIR = "/tmp/pdftest/db-ui"
shutil.rmtree(DB_DIR, ignore_errors=True)
os.makedirs(DB_DIR, exist_ok=True)
env = dict(os.environ, MEMORY_DB=os.path.join(DB_DIR, "memory.db"),
           PYTHONPATH=os.path.join(ROOT, "src"))
server = subprocess.Popen(
    ["/tmp/venv-web/bin/python", "-m", "uvicorn", "agent.app:app",
     "--port", "8124"],
    cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

results = []


def check(name, ok, extra=""):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name
          + ((" | " + str(extra)[:120]) if extra else ""))


try:
    for _ in range(50):
        try:
            urllib.request.urlopen("http://127.0.0.1:8124/api/archives")
            break
        except Exception:
            time.sleep(0.3)
    with open("/tmp/pdftest/paper.pdf", "rb") as f:
        data = f.read()
    req = urllib.request.Request(
        "http://127.0.0.1:8124/api/import?filename=paper.pdf",
        data=data, method="POST")
    urllib.request.urlopen(req).read()

    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:160]))
        page.goto("http://127.0.0.1:8124/")
        page.wait_for_timeout(1500)

        # 首页与导航
        check("首页加载", page.evaluate(
            "document.querySelector('#page-home').classList"
            ".contains('active')"))
        check("首页统计有文档", page.evaluate(
            "Number(document.querySelector('#stat-docs')"
            ".textContent) >= 1"))
        for name in ["docs", "project", "tasks", "graph", "review",
                     "home"]:
            page.click(f"#nav button[data-page='{name}']")
            page.wait_for_timeout(700)
            check(f"导航-{name}", page.evaluate(
                f"document.querySelector('#page-{name}')"
                ".classList.contains('active')"))
        page.evaluate("showPage('settings')")
        page.wait_for_timeout(700)
        check("导航-settings", page.evaluate(
            "document.querySelector('#page-settings')"
            ".classList.contains('active')"))

        # 深色 / 界面缩放
        page.click("#dark-toggle")
        page.wait_for_timeout(300)
        check("深色模式开", page.evaluate(
            "document.body.classList.contains('dark')"))
        page.click("#dark-toggle")
        page.wait_for_timeout(300)
        check("深色模式关", page.evaluate(
            "!document.body.classList.contains('dark')"))
        page.click("#ui-font-up")
        page.wait_for_timeout(300)
        check("界面放大", page.evaluate(
            "document.querySelector('#ui-font-label')"
            ".textContent !== '100%'"))
        page.evaluate("applyUiZoom(1.15)")

        # 新建存档 -> 对话页，文件暂存标签
        page.click("#new-archive")
        page.wait_for_timeout(1200)
        check("新建存档进对话页", page.evaluate(
            "document.querySelector('#page-chat')"
            ".classList.contains('active')"))
        with open("/tmp/pdftest/note.txt", "w") as f:
            f.write("测试笔记：记忆系统需要冲突裁决。\n" * 5)
        page.set_input_files("#chat-upload", "/tmp/pdftest/note.txt")
        page.wait_for_timeout(800)
        check("文件暂存标签", page.evaluate(
            "document.querySelectorAll('#chat-attach .attach-tag, "
            "#chat-attach > *').length >= 1"))
        page.evaluate(
            "document.querySelector('#chat-attach .x, "
            "#chat-attach button')?.click()")
        page.wait_for_timeout(500)

        # 文档库：点进阅读器 -> 返回 -> 再进 -> 侧栏返回
        page.click("#nav button[data-page='docs']")
        page.wait_for_timeout(1000)
        check("文档库有卡片", page.evaluate(
            "document.querySelectorAll('#doc-grid .card, "
            "#doc-grid [data-doc]').length >= 1"))
        page.evaluate("openDoc('paper.pdf')")
        page.wait_for_timeout(4500)
        check("阅读器打开", page.evaluate(
            "!!document.querySelector('#pdf-viewer') && "
            "document.querySelectorAll('.pdfViewer .page').length > 0"))
        page.evaluate(
            "[...document.querySelectorAll('.reader-bar button')]"
            ".find(b => b.textContent.includes('文档库'))?.click()")
        page.wait_for_timeout(1000)
        check("阅读器返回文档库", page.evaluate(
            "document.querySelector('#doc-detail').style.display"
            " === 'none' && document.querySelector('#doc-grid')"
            ".style.display !== 'none'"))
        page.evaluate("openDoc('paper.pdf')")
        page.wait_for_timeout(4500)
        page.click("#nav button[data-page='docs']")
        page.wait_for_timeout(1000)
        check("侧栏文档库返回列表", page.evaluate(
            "document.querySelector('#doc-detail').style.display"
            " === 'none'"))
        page.evaluate("openDoc('paper.pdf')")
        page.wait_for_timeout(4500)
        page.wait_for_selector(".pdfViewer .page .textLayer span",
                               timeout=20000)
        page.wait_for_timeout(1200)

        def select_abstract():
            box = page.evaluate("""() => {
              const spans = [...document.querySelectorAll(
                '.pdfViewer .page[data-page-number="1"] .textLayer span')]
                .filter(x => x.textContent.trim().length > 3);
              const si = spans.findIndex(
                x => x.textContent.includes('We introduce'));
              spans[si].scrollIntoView({block: 'center'});
              const a = spans[si].getBoundingClientRect();
              const b = spans[si + 12].getBoundingClientRect();
              return {x1: a.left + 2, y1: a.top + a.height / 2,
                      x2: b.right - 2, y2: b.top + b.height / 2};
            }""")
            page.wait_for_timeout(500)
            page.mouse.move(box["x1"], box["y1"])
            page.mouse.down()
            page.mouse.move(box["x2"], box["y2"], steps=25)
            page.mouse.up()
            page.wait_for_timeout(1200)
            return box

        # 划选弹窗 / 颜色 / 透明度 / 保存
        select_abstract()
        check("划选弹窗出现", page.evaluate(
            "!!document.querySelector('#sel-popup')"))
        check("颜色按钮齐全", page.evaluate(
            "document.querySelectorAll('.sel-color').length >= 8"))
        check("透明度滑杆", page.evaluate(
            "!!document.querySelector('#mark-opacity')"))
        check("蓝色预览可见", page.evaluate(
            "document.querySelectorAll('.mark-preview rect')"
            ".length > 0"))
        check("官方黄色层已隐藏", page.evaluate(
            "getComputedStyle(document.querySelector("
            "'.annotationEditorLayer')).display === 'none'"))
        page.evaluate(
            "document.querySelector('.sel-color').click()")
        page.wait_for_timeout(1500)
        check("高亮保存+右侧列表", page.evaluate(
            "document.querySelectorAll('#mark-list .note-item')"
            ".length >= 1"))
        check("保存不重开文档", page.evaluate(
            "!!document.querySelector('#pdf-viewer')"))

        # 右键菜单位置 + 删除
        pt = page.evaluate("""() => {
          const spans = [...document.querySelectorAll(
            '.pdfViewer .page[data-page-number="1"] .textLayer span')]
            .filter(x => x.textContent.trim().length > 3);
          const si = spans.findIndex(
            x => x.textContent.includes('We introduce'));
          const a = spans[si].getBoundingClientRect();
          return {x: a.left + 80, y: a.top + a.height / 2};
        }""")
        page.mouse.click(pt["x"], pt["y"], button="right")
        page.wait_for_timeout(600)
        menu = page.evaluate("""() => {
          const m = document.querySelector('#mark-menu');
          if (!m) return null;
          const r = m.getBoundingClientRect();
          return {left: r.left, top: r.top};
        }""")
        check("右键删除菜单出现", menu is not None)
        if menu:
            check("菜单贴着鼠标",
                  abs(menu["left"] - pt["x"]) < 30
                  and abs(menu["top"] - pt["y"]) < 30,
                  f"menu={menu} click={pt}")
        page.evaluate(
            "document.querySelector('#mark-menu button')?.click()")
        page.wait_for_timeout(1500)
        check("右键删除后标注清空", page.evaluate(
            "document.querySelectorAll('#mark-list .note-item')"
            ".length === 0"))

        # 下划线
        select_abstract()
        page.evaluate("document.querySelector('#pop-underline')"
                      "?.click()")
        page.wait_for_timeout(1500)
        check("下划线保存", page.evaluate(
            "document.querySelectorAll('#mark-list .note-item')"
            ".length >= 1"))
        page.evaluate(
            "document.querySelector('#mark-list .del')?.click()")
        page.wait_for_timeout(1200)
        check("侧栏删除标注", page.evaluate(
            "document.querySelectorAll('#mark-list .note-item')"
            ".length === 0"))

        # 点空白取消
        select_abstract()
        check("再次划选弹窗", page.evaluate(
            "!!document.querySelector('#sel-popup')"))
        blank = page.evaluate("""() => {
          const p = document.querySelector(
            '.pdfViewer .page[data-page-number="1"]');
          const r = p.getBoundingClientRect();
          return {x: r.left + 30, y: r.top + 30};
        }""")
        page.mouse.click(blank["x"], blank["y"])
        page.wait_for_timeout(700)
        check("点空白取消弹窗", page.evaluate(
            "!document.querySelector('#sel-popup')"))

        # 文档内搜索 / 缩放 / 大纲
        page.fill("#reader-search", "InternVideo2")
        page.keyboard.press("Enter")
        page.wait_for_timeout(1200)
        check("文档内搜索有结果", page.evaluate(
            "(document.querySelector('#reader-search-count')"
            "?.textContent || '').length > 0"))
        scale0 = page.evaluate("pdfState.viewer.currentScale")
        page.click("#reader-font-up")
        page.wait_for_timeout(900)
        check("阅读器放大", page.evaluate(
            "pdfState.viewer.currentScale") > scale0)
        page.click("#reader-font-down")
        page.wait_for_timeout(900)
        check("大纲条目可点", page.evaluate(
            "document.querySelectorAll('.outline-item').length > 0"))
        check("译整页/生成闪卡按钮", page.evaluate(
            "!!document.querySelector('#reader-translate-page')"))

        # 事务增删
        page.click("#nav button[data-page='tasks']")
        page.wait_for_timeout(800)
        page.fill("#task-input", "自测待办")
        page.click("#task-add")
        page.wait_for_timeout(1000)
        check("事务添加", page.evaluate(
            "document.querySelector('#task-list')"
            ".textContent.includes('自测待办')"))

        # 复习 / 图谱 / 项目页内容
        page.click("#nav button[data-page='review']")
        page.wait_for_timeout(900)
        check("复习页加载", page.evaluate(
            "document.querySelector('#page-review')"
            ".textContent.trim().length > 0"))
        page.click("#nav button[data-page='graph']")
        page.wait_for_timeout(900)
        check("图谱页加载", page.evaluate(
            "document.querySelector('#page-graph')"
            ".textContent.trim().length > 0"))
        page.click("#nav button[data-page='project']")
        page.wait_for_timeout(900)
        check("项目页加载", page.evaluate(
            "document.querySelector('#page-project')"
            ".textContent.trim().length > 0"))

        # 文档库上传 txt
        page.click("#nav button[data-page='docs']")
        page.wait_for_timeout(900)
        page.set_input_files("#upload", "/tmp/pdftest/note.txt")
        page.wait_for_timeout(2500)
        check("文档库上传", page.evaluate(
            "document.querySelector('#doc-grid')"
            ".textContent.includes('note.txt')"))

        # 底部组件固定：侧栏底部 + 输入框不滚动就能看到
        page.evaluate("applyUiZoom(1.15); showPage('chat')")
        page.wait_for_timeout(800)
        # 图谱多跳推理查询框
        page.evaluate("showPage('graph')")
        page.wait_for_timeout(600)
        page.fill("#path-from", "InternVideo")
        page.fill("#path-to", "video")
        page.click("text=查关联路径")
        page.wait_for_timeout(1200)
        # 文献检索入口
        page.evaluate("showPage('docs')")
        page.wait_for_timeout(600)
        check("文献检索入口存在",
              page.locator("#lit-query").count() == 1
              and page.locator("text=谷歌学术").count() >= 1)
        check("图谱多跳推理有结果",
              len(page.inner_text("#path-result")) > 0,
              page.inner_text("#path-result"))
        check("底部组件贴底可见", page.evaluate("""() => {
          const nav = document.querySelector('#dark-toggle')
            .getBoundingClientRect();
          const comp = document.querySelector('#composer-bar')
            .getBoundingClientRect();
          return nav.bottom <= innerHeight + 2
            && comp.bottom <= innerHeight + 2
            && document.documentElement.scrollHeight <= innerHeight + 2;
        }"""))
        check("无页面脚本错误", not errors, errors[:2])
        browser.close()
finally:
    server.terminate()

passed = sum(1 for _, ok in results if ok)
print(f"\n{passed}/{len(results)} 通过")
failed = [n for n, ok in results if not ok]
if failed:
    print("失败:", "、".join(failed))
