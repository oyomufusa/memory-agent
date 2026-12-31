"""双击启动：后台起服务，打开软件窗口（内嵌 WebView，不经浏览器）。

没有 pywebview 时退回打开浏览器。服务已在跑就直接开窗口连现有服务。
关窗口即退出，服务随之结束。
"""
import os
import socket
import sys
import threading
import time
import traceback
import webbrowser

# 打包成 exe 后 __file__ 在临时解压目录，数据/.env 必须落在 exe 旁边
if getattr(sys, "frozen", False):
    ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
URL = "http://127.0.0.1:8000"


def read_host() -> str:
    """多端访问开关：.env 里 MEMORY_HOST=0.0.0.0 时局域网可访问。"""
    try:
        with open(os.path.join(ROOT, ".env"), encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("MEMORY_HOST="):
                    return line.strip().split("=", 1)[1].strip() or "127.0.0.1"
    except OSError:
        pass
    return "127.0.0.1"


def port_busy() -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", 8000)) == 0


def wait_ready(timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_busy():
            return True
        time.sleep(0.2)
    return False


def open_window() -> bool:
    """用 pywebview 打开软件窗口；不可用时返回 False 退回浏览器。"""
    try:
        import webview
    except ImportError:
        return False
    webview.create_window(
        "多粒度记忆增强的知识管理智能体", URL,
        width=1280, height=860, min_size=(900, 600))
    webview.start()
    return True


if __name__ == "__main__":
    try:
        if not port_busy():
            import uvicorn
            from agent.app import app
            server = uvicorn.Server(uvicorn.Config(
                app, host=read_host(), port=8000,
                log_level="warning", log_config=None))
            threading.Thread(target=server.run, daemon=True).start()
            wait_ready()
        if not open_window():
            webbrowser.open(URL)
            # 退回浏览器时保持进程存活，服务不随启动器退出
            while True:
                time.sleep(3600)
    except Exception:
        with open(os.path.join(ROOT, "launcher.log"), "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        raise
