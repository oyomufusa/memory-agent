"""第二步验收：冲突裁决、去重、版本历史、提炼写入。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.extract import apply_extraction, extract_memories
from agent.model import FakeModel
from agent.store import MemoryStore
from agent.tools import execute_tool


class ConflictTest(unittest.TestCase):
    def test_new_fact_supersedes_old(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        d1 = store.save_fact("用户12月考六级", layer="task", key="exam.cet6.date")
        d2 = store.save_fact("用户明年3月考六级", layer="task", key="exam.cet6.date")
        self.assertEqual(d1["action"], "created")
        self.assertEqual(d2["action"], "superseded")
        self.assertEqual(d2["superseded_id"], d1["item"].id)
        self.assertEqual(d2["item"].version, 2)
        # 检索只应命中新说法
        results = store.search("六级")
        self.assertEqual([r.content for r in results], ["用户明年3月考六级"])
        # 旧条目保留且标记失效
        old = store.get(d1["item"].id)
        self.assertEqual(old.status, "superseded")
        self.assertEqual(old.superseded_by, d2["item"].id)
        self.assertIsNotNone(old.valid_to)

    def test_same_content_is_duplicate(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户喜欢喝美式", layer="preference", key="pref.coffee")
        d = store.save_fact("用户喜欢喝美式", layer="preference", key="pref.coffee")
        self.assertEqual(d["action"], "duplicate")
        self.assertEqual(len(store.history("pref.coffee")), 1)

    def test_history_lists_all_versions(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("12月", key="exam.cet6.date")
        store.save_fact("明年3月", key="exam.cet6.date")
        store.save_fact("明年6月", key="exam.cet6.date")
        hist = store.history("exam.cet6.date")
        self.assertEqual([h.version for h in hist], [1, 2, 3])
        self.assertEqual([h.status for h in hist],
                         ["superseded", "superseded", "active"])

    def test_no_key_no_adjudication(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save("一条普通知识")
        store.save("一条普通知识")
        self.assertEqual(len(store.search("普通知识")), 2)

    def test_history_tool(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        execute_tool(store, "save_knowledge",
                     {"content": "12月考六级", "key": "exam.cet6.date"})
        execute_tool(store, "save_knowledge",
                     {"content": "3月考六级", "key": "exam.cet6.date"})
        result = execute_tool(store, "memory_history", {"key": "exam.cet6.date"})
        self.assertEqual(len(result["history"]), 2)
        self.assertEqual(result["history"][0]["status"], "superseded")


class SearchTest(unittest.TestCase):
    def test_multiword_query_matches_by_tokens(self):
        # 真模型实测：会搜“六级 考试日期”，整串子串匹配查空，分词后应命中
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户的英语六级（CET-6）考试已改期到明年3月",
                        layer="task", key="exam.cet6.date")
        store.save("一条无关的知识")
        results = store.search("六级 考试 日期")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].key, "exam.cet6.date")


class ExtractTest(unittest.TestCase):
    def test_extract_and_apply_with_conflict(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户12月考六级", layer="task", key="exam.cet6.date")
        model = FakeModel([{
            "content": '[{"key": "exam.cet6.date", "content": "用户明年3月考六级",'
                       ' "layer": "task"}]',
            "tool_calls": [],
        }])
        items = extract_memories(model, "用户：六级改到明年3月了")
        decisions = apply_extraction(store, items)
        self.assertEqual(decisions[0]["action"], "superseded")
        self.assertEqual(store.active_by_key("exam.cet6.date").content,
                         "用户明年3月考六级")

    def test_search_result_carries_key(self):
        # 搜索结果带 key，模型改说法时复用原 key 而不是猜。
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户喜欢喝美式咖啡", layer="preference",
                        key="preference.coffee.drink")
        result = execute_tool(store, "search_knowledge", {"query": "咖啡"})
        self.assertEqual(result["results"][0]["key"], "preference.coffee.drink")
        self.assertEqual(result["results"][0]["version"], 1)

    def test_extract_tolerates_garbage(self):
        model = FakeModel([{"content": "我觉得没什么要记的", "tool_calls": []}])
        self.assertEqual(extract_memories(model, "闲聊"), [])


if __name__ == "__main__":
    unittest.main()
