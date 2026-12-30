"""阶段1验收测试：存/查、落盘、循环、错误回喂、步数上限。

运行（项目根目录）：python -m unittest discover -s tests -v
（需先把 src 加入 PYTHONPATH，见 README）
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.loop import run_agent
from agent.model import FakeModel, tool_call
from agent.store import MemoryStore
from agent.tools import execute_tool


class StoreTest(unittest.TestCase):
    def test_save_and_search(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save("用户12月考六级", layer="task")
        results = store.search("六级")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].layer, "task")
        self.assertEqual(results[0].status, "active")

    def test_persistence_across_reopen(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "m.db"
            first = MemoryStore(db)
            first.save("重启后还在")
            first.close()  # Windows 下不关连接会锁文件，临时目录删不掉
            reopened = MemoryStore(db)
            self.assertEqual(len(reopened.search("重启")), 1)
            reopened.close()

    def test_invalid_input_rejected(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        with self.assertRaises(ValueError):
            store.save("   ")
        with self.assertRaises(ValueError):
            store.save("内容", layer="不存在的层")


class LoopTest(unittest.TestCase):
    def test_loop_saves_then_answers(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        model = FakeModel([
            {"content": None, "tool_calls": [
                tool_call("c1", "save_knowledge", {"content": "用户喜欢喝美式"})]},
            {"content": "记住了。", "tool_calls": []},
        ])
        result = run_agent(model, store, "记住我喜欢喝美式")
        self.assertEqual(result["answer"], "记住了。")
        self.assertEqual(len(store.search("美式")), 1)
        self.assertEqual(result["trace"][0]["tool"], "save_knowledge")

    def test_tool_error_fed_back_not_raised(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        result = execute_tool(store, "save_knowledge", {"content": ""})
        self.assertIn("error", result)
        result = execute_tool(store, "no_such_tool", {})
        self.assertIn("error", result)

    def test_max_steps_stops_runaway(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        endless = [{"content": None, "tool_calls": [
            tool_call(f"c{i}", "search_knowledge", {"query": "x"})]}
            for i in range(20)]
        result = run_agent(FakeModel(endless), store, "查", max_steps=3)
        self.assertIn("error", result)
        self.assertEqual(len(result["trace"]), 3)


if __name__ == "__main__":
    unittest.main()
