"""第三步验收：事件存档顺序、回放复现、关裁决策略差异。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.loop import run_agent
from agent.model import FakeModel, tool_call
from agent.replay import collect_saves, compare_strategies, replay
from agent.store import MemoryStore


def run_reschedule(store):
    """跑两轮假模型对话：存12月 -> 改3月。"""
    run_agent(FakeModel([
        {"content": None, "tool_calls": [
            tool_call("c1", "save_knowledge",
                      {"content": "用户12月考六级", "layer": "task",
                       "key": "exam.cet6.date"})]},
        {"content": "记住了", "tool_calls": []},
    ]), store, "记住：我12月考六级")
    run_agent(FakeModel([
        {"content": None, "tool_calls": [
            tool_call("c2", "save_knowledge",
                      {"content": "用户明年3月考六级", "layer": "task",
                       "key": "exam.cet6.date"})]},
        {"content": "已更新", "tool_calls": []},
    ]), store, "六级改到明年3月了")


class EventTest(unittest.TestCase):
    def test_events_logged_in_order(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        run_reschedule(store)
        types = [e["type"] for e in store.list_events()]
        self.assertEqual(
            types,
            ["user_message", "tool_call", "tool_result", "assistant_answer"] * 2,
        )

    def test_replay_reproduces_active_state(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        run_reschedule(store)
        saves = collect_saves(store.list_events())
        self.assertEqual(len(saves), 2)
        result = replay(saves, adjudication=True)
        self.assertEqual(result["active_count"], 1)
        self.assertEqual(result["active"][0]["content"], "用户明年3月考六级")
        self.assertEqual(result["decisions"], ["created", "superseded"])

    def test_without_adjudication_old_fact_stays_active(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        run_reschedule(store)
        cmp = compare_strategies(store.list_events())
        self.assertEqual(cmp["with_adjudication"]["active_count"], 1)
        # 关裁决：新旧两种说法同时有效，查询会打架——这就是要量化的差异
        self.assertEqual(cmp["without_adjudication"]["active_count"], 2)


if __name__ == "__main__":
    unittest.main()
