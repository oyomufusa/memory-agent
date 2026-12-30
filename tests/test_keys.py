"""key 规范化测试：防同一件事两种 key 导致裁决不触发（实测故障）。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.loop import run_agent
from agent.model import FakeModel
from agent.store import MemoryStore, normalize_key


class NormalizeKeyTest(unittest.TestCase):
    def test_format_unified(self):
        self.assertEqual(normalize_key("Preference.Coffee-Drink"),
                         "preference.coffee.drink")
        self.assertEqual(normalize_key(" exam_cet6/date "), "exam.cet6.date")
        self.assertIsNone(normalize_key(""))
        self.assertIsNone(normalize_key(None))


class PrefixReuseTest(unittest.TestCase):
    def test_shorter_key_reuses_existing_longer(self):
        # 实测场景：已有 preference.coffee.drink（拿铁），
        # 模型新存 preference.coffee（美式），应复用旧 key 并触发裁决。
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户现在喜欢喝拿铁", layer="preference",
                        key="preference.coffee.drink")
        d = store.save_fact("用户平时喝美式咖啡", layer="preference",
                            key="preference.coffee")
        self.assertEqual(d["action"], "superseded")
        self.assertEqual(d["item"].key, "preference.coffee.drink")
        self.assertEqual(d["canonicalized_from"], "preference.coffee")
        self.assertEqual(len(store.active_facts()), 1)

    def test_longer_key_reuses_existing_shorter(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户住在长沙", key="user.city")
        d = store.save_fact("用户搬到武汉", key="user.city.residence")
        self.assertEqual(d["action"], "superseded")
        self.assertEqual(d["item"].key, "user.city")

    def test_unrelated_keys_not_merged(self):
        # exam.cet6.date 与 exam.cet6.score 是两件事，不能合并。
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户明年3月考六级", layer="task",
                        key="exam.cet6.date")
        d = store.save_fact("用户六级考了520分", layer="knowledge",
                            key="exam.cet6.score")
        self.assertEqual(d["action"], "created")
        self.assertEqual(len(store.active_facts()), 2)


class KeyRegistryPromptTest(unittest.TestCase):
    def test_existing_keys_injected_into_system_prompt(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户现在喜欢喝拿铁", layer="preference",
                        key="preference.coffee.drink")
        model = FakeModel([{"content": "好的。", "tool_calls": []}])
        run_agent(model, store, "我平时都喝美式")
        system = model.calls[0][0]["content"]
        self.assertIn("preference.coffee.drink", system)


if __name__ == "__main__":
    unittest.main()
