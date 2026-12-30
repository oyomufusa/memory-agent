import unittest

from agent.store import MemoryStore


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(":memory:")
        self.addCleanup(self.store.close)

    def test_archive_messages_and_memory_link(self):
        a = self.store.create_archive()
        self.store.add_message(a["id"], "user", "记住我12月考六级")
        self.store.add_message(a["id"], "assistant", "已记下")
        self.store.archive_id = a["id"]
        item = self.store.save("用户12月考六级", layer="task",
                               key="exam.cet6.date")
        self.assertEqual(item.archive_id, a["id"])
        msgs = self.store.list_messages(a["id"])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.store.update_archive(a["id"], title="六级备考",
                                  summary="考试日期")
        got = self.store.get_archive(a["id"])
        self.assertEqual(got["title"], "六级备考")
        self.assertEqual(len(self.store.list_archives()), 1)


if __name__ == "__main__":
    unittest.main()
