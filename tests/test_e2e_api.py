"""端到端 API 测试：把手动点界面的检查变成自动跑。"""
import os
import tempfile
import unittest

os.environ.setdefault("MEMORY_DB", tempfile.mktemp(suffix=".db"))
os.environ.setdefault("ENV_FILE", tempfile.mktemp(suffix=".env"))

try:
    from fastapi.testclient import TestClient

    from agent.app import app
    HAS_WEB = True
except ImportError:
    HAS_WEB = False


@unittest.skipUnless(HAS_WEB, "需要 fastapi")
class E2EApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = TestClient(app)

    def test_full_flow(self):
        c = self.c
        self.assertEqual(c.get("/").status_code, 200)
        a = c.post("/api/archives", json={"title": "操作系统"}).json()
        self.assertTrue(a["id"])
        r = c.post(f"/api/import?filename=笔记.md&archive_id={a['id']}",
                   content="# 进程\n进程是资源分配单位。\n\n# 死锁\n四个必要条件。".encode())
        self.assertGreaterEqual(r.json()["chunks"], 1)
        docs = c.get("/api/documents").json()["documents"]
        self.assertTrue(any(d["filename"] == "笔记.md" for d in docs))
        self.assertTrue(c.patch("/api/documents/笔记.md",
                                json={"name": "OS笔记.md"}).json()["renamed"])
        deck = c.post("/api/decks", json={"name": "期末"}).json()
        self.assertTrue(c.patch(f"/api/decks/{deck['id']}",
                                json={"name": "期末冲刺"}).json()["renamed"])
        self.assertTrue(c.delete(f"/api/decks/{deck['id']}").json()["deleted"])
        self.assertGreaterEqual(
            c.delete("/api/documents/OS笔记.md").json()["chunks"], 1)
        self.assertIn("document_count", c.get("/api/overview").json())
        self.assertIn("saves", c.get("/api/replay").json())
