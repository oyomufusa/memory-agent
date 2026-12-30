import unittest

from agent.loop import run_agent
from agent.model import FakeModel
from agent.store import MemoryStore


class CitationTest(unittest.TestCase):
    def test_sources_collected_from_search(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户明年3月考六级", layer="task", key="exam.cet6.date")
        model = FakeModel([
            {"tool_calls": [{"id": "1", "name": "search_knowledge",
                             "arguments": {"query": "六级"}}]},
            {"content": "你明年3月考六级 [记忆#1]。"},
        ])
        result = run_agent(model, store, "我什么时候考六级？")
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["key"], "exam.cet6.date")

    def test_contradiction_near_duplicate(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户喜欢喝美式咖啡不加糖", layer="preference",
                        key="preference.coffee")
        store.save_fact("用户喜欢喝美式咖啡不加奶", layer="preference",
                        key="preference.drink")
        report = store.find_contradictions()
        self.assertTrue(report)


class TaskTest(unittest.TestCase):
    def test_task_crud(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        t = store.add_task("交任务书", "2026-12-31")
        self.assertEqual(len(store.list_tasks()), 1)
        store.toggle_task(t["id"])
        self.assertEqual(store.list_tasks()[0]["done"], 1)
        store.delete_task(t["id"])
        self.assertEqual(store.list_tasks(), [])


class MoreFeaturesTest(unittest.TestCase):
    def test_mcp_tools(self):
        from agent.mcp_server import handle
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        r = handle(store, {"jsonrpc": "2.0", "id": 1,
                           "method": "tools/list"})
        self.assertGreaterEqual(len(r["result"]["tools"]), 5)
        handle(store, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                       "params": {"name": "save_memory", "arguments": {
                           "content": "用户明年3月考六级",
                           "key": "exam.cet6.date", "layer": "task"}}})
        r = handle(store, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                           "params": {"name": "search_memory",
                                      "arguments": {"query": "六级"}}})
        self.assertIn("3月", r["result"]["content"][0]["text"])

    def test_export_import_graph(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("用户喜欢喝拿铁咖啡", layer="preference",
                        key="preference.coffee")
        store.save_fact("用户咖啡要少糖", layer="preference",
                        key="preference.sugar")
        data = store.export_all()
        self.assertEqual(len(data["memories"]), 2)
        store2 = MemoryStore(":memory:")
        self.addCleanup(store2.close)
        store2.import_all(data)
        self.assertEqual(len(store2.active_facts()), 2)
        graph = store.graph_data()
        self.assertEqual(len(graph["nodes"]), 2)
        self.assertTrue(graph["edges"])

    def test_hybrid_semantic(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        store.save_fact("进程是操作系统资源分配的基本单位", layer="knowledge")
        hits = store.search("资源分配与进程")
        self.assertTrue(hits)


class OverviewSyncTest(unittest.TestCase):
    def test_home_counts_follow_deletion(self):
        from agent.ingest import import_document
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        import_document(store, "a.md",
                        "# 进程\n进程是资源分配单位。".encode())
        before = len(store.active_facts())
        self.assertGreater(before, 0)
        store.delete_document("a.md")
        self.assertEqual(len(store.active_facts()), 0)
        self.assertEqual(store.list_documents(), [])


class FlashcardGroupTest(unittest.TestCase):
    def test_groups_and_manual_crud(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        a = store.create_archive("操作系统")["id"]
        cid = store.add_flashcard("什么是进程？", "资源分配单位",
                                  source="手动添加", archive_id=a)
        store.add_flashcard("孤儿卡", "无对话", source="手动添加")
        groups = store.flashcard_groups()
        self.assertEqual(groups[0]["title"], "操作系统")
        self.assertEqual(groups[0]["total"], 1)
        self.assertEqual(groups[-1]["title"], "未归入对话")
        self.assertTrue(store.update_flashcard_content(
            cid, "进程定义？", "资源分配的基本单位"))
        cards = store.list_flashcards_by_archive(a)
        self.assertEqual(cards[0]["question"], "进程定义？")
