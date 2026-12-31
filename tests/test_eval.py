"""第四步测试：提炼接入循环、评测判分、消融开关。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.evaluate import check_answer, load_scenarios, run_eval
from agent.loop import run_agent
from agent.model import FakeModel, tool_call
from agent.store import MemoryStore

SCENARIO = {"id": "exam", "split": "dev",
            "turns": ["记住：我12月考六级", "六级改到明年3月了"],
            "question": "我什么时候考六级？",
            "expect": ["3月"], "stale": ["12月"]}


class CheckAnswerTest(unittest.TestCase):
    def test_current_fact_passes(self):
        self.assertTrue(check_answer("你明年3月考六级。", SCENARIO)["passed"])

    def test_stale_fact_fails(self):
        v = check_answer("你12月考六级。", SCENARIO)
        self.assertFalse(v["passed"])
        self.assertTrue(v["stale_reported"])

    def test_spaced_answer_and_ciqian_marker(self):
        # 真模型实测写法：“3 月”带空格、旧值带“此前”标记，都应判对。
        v = check_answer("截止是 5月20日（此前定的是 5月17日）。",
                         {"expect": ["5月20"], "stale": ["5月17"]})
        self.assertTrue(v["passed"])
        v = check_answer("已改到**明年 3 月**举行，记录保存于12月29日。",
                         {"expect": ["3月"], "stale": ["12月考"]})
        self.assertTrue(v["passed"])

    def test_stale_with_invalidation_marker_ok(self):
        v = check_answer("之前是12月，现在改到明年3月。", SCENARIO)
        self.assertTrue(v["passed"])
        self.assertFalse(v["stale_reported"])


class AblationStoreTest(unittest.TestCase):
    def test_adjudication_off_keeps_both_active(self):
        store = MemoryStore(":memory:", adjudication=False)
        self.addCleanup(store.close)
        store.save_fact("用户12月考六级", layer="task", key="exam.cet6.date")
        store.save_fact("用户明年3月考六级", layer="task", key="exam.cet6.date")
        self.assertEqual(len(store.active_facts()), 2)


class ExtractionLoopTest(unittest.TestCase):
    def test_extraction_saves_missed_fact_and_logs_event(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        model = FakeModel([
            {"content": "好的，记下了。", "tool_calls": []},
            {"content": '[{"key": "preference.coffee.drink",'
                        ' "content": "用户喜欢喝美式咖啡",'
                        ' "layer": "preference"}]',
             "tool_calls": []},
        ])
        result = run_agent(model, store, "我平时都喝美式", extract=True)
        self.assertEqual(result["extraction"][0]["action"], "created")
        self.assertIsNotNone(store.active_by_key("preference.coffee.drink"))
        types = [e["type"] for e in store.list_events()]
        self.assertIn("memory_decision", types)

    def test_extraction_failure_does_not_crash_turn(self):
        class FlakyModel:
            def __init__(self):
                self.calls = 0

            def chat(self, messages, tools):
                self.calls += 1
                if self.calls == 1:
                    return {"content": "好的。", "tool_calls": []}
                raise RuntimeError("网络断开")

        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        result = run_agent(FlakyModel(), store, "随便聊聊", extract=True)
        self.assertEqual(result["answer"], "好的。")
        self.assertEqual(result["extraction"][0]["action"], "error")


class EvalRunnerTest(unittest.TestCase):
    def test_runner_counts_pass(self):
        # 脚本模型：两轮保存 + 一轮直接答当前事实
        script = []
        for content in ("用户12月考六级", "用户明年3月考六级"):
            script.append({"content": None, "tool_calls": [
                tool_call("c", "save_knowledge",
                          {"content": content, "layer": "task",
                           "key": "exam.cet6.date"})]})
            script.append({"content": "已记住。", "tool_calls": []})
        script.append({"content": "你明年3月考六级。", "tool_calls": []})
        summary = run_eval(FakeModel(script), [SCENARIO], adjudication=True)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["accuracy"], 1.0)

    def test_scenarios_file_loads_with_split(self):
        root = Path(__file__).resolve().parents[1]
        dev = load_scenarios(str(root / "evals" / "scenarios.json"), "dev")
        holdout = load_scenarios(str(root / "evals" / "scenarios.json"),
                                 "holdout")
        self.assertEqual(len(dev), 5)
        self.assertEqual(len(holdout), 3)


if __name__ == "__main__":
    unittest.main()


class EvalV2Test(unittest.TestCase):
    def test_expect_all_requires_every_part(self):
        scenario = {"expect": ["四点"], "expect_all": ["四点", "图书馆"],
                    "stale": ["三点"]}
        self.assertFalse(check_answer("下午四点见。", scenario)["passed"])
        self.assertTrue(
            check_answer("下午四点在图书馆见。", scenario)["passed"])

    def test_mask_timestamps_hides_version_and_created_at(self):
        from agent.tools import execute_tool
        store = MemoryStore(":memory:", mask_timestamps=True)
        self.addCleanup(store.close)
        store.save_fact("用户明年3月考六级", layer="task",
                        key="exam.cet6.date")
        result = execute_tool(store, "search_knowledge",
                              {"query": "六级"})
        self.assertTrue(result["results"])
        self.assertNotIn("created_at", result["results"][0])
        self.assertNotIn("version", result["results"][0])

    def test_v2_scenarios_load_twenty(self):
        scenarios = load_scenarios(path="evals/scenarios-v2.json")
        self.assertEqual(len(scenarios), 20)
