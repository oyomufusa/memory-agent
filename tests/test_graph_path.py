"""图谱多跳推理：BFS 最短关联路径。"""
import unittest

from agent.store import MemoryStore


class GraphPathTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(":memory:")
        self.addCleanup(self.store.close)
        # A-关键词- B -同主题- C，A 与 C 无直接边时应走两跳
        self.store.save_fact("视频理解需要时空编码器提取特征",
                             layer="knowledge", key="video.encoder")
        self.store.save_fact("时空编码器输出送入语言模型对齐",
                             layer="knowledge", key="video.align")
        self.store.save_fact("语言模型对齐后生成视频描述文本",
                             layer="knowledge", key="video.caption")

    def test_multi_hop_path_found(self):
        result = self.store.graph_path("视频理解", "描述文本")
        self.assertTrue(result["found"], result)
        self.assertGreaterEqual(result["hops"], 1)
        self.assertIn("视频理解",
                      result["path"][0]["node"]["content"])

    def test_unknown_node_reports_error(self):
        result = self.store.graph_path("不存在的概念xyz", "视频")
        self.assertFalse(result["found"])


if __name__ == "__main__":
    unittest.main()
