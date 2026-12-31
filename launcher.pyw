"""双击启动：服务已在跑就直接打开浏览器；没跑就后台起服务再打开。"""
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


if __name__ == "__main__":
    try:
        if port_busy():
            webbrowser.open(URL)
        else:
            threading.Timer(1.5, lambda: webbrowser.open(URL)).start()
            import uvicorn
            from agent.app import app
            uvicorn.run(app, host=read_host(), port=8000, log_level="warning", log_config=None)
    except Exception:
        with open(os.path.join(ROOT, "launcher.log"), "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        raise
