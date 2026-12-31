"""向量索引：自动补齐逻辑 + 跨语言语义检索（假 embedder 模拟 bge-m3）。

真 bge-m3 的中英同义向量方向接近；这里用手工向量模拟同一语义
中英文同方向，验证检索融合能把英文文档排到中文查询前面。
"""
import unittest
from unittest import mock

from agent import embeddings
from agent.store import MemoryStore


def fake_embed(texts):
    out = []
    for t in texts:
        if "视频" in t or "video" in t.lower():
            out.append([1.0, 0.0, 0.0])
        elif "咖啡" in t or "coffee" in t.lower():
            out.append([0.0, 1.0, 0.0])
        else:
            out.append([0.0, 0.0, 1.0])
    return out


class EmbeddingTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(":memory:")
        self.store.save_fact("InternVideo2 is a video foundation "
                             "model for understanding.",
                             layer="knowledge", key="doc.video")
        self.store.save_fact("用户喜欢喝拿铁咖啡。",
                             layer="preference", key="pref.coffee")

    def tearDown(self):
        self.store.close()

    def test_backfill_and_cross_language_search(self):
        with mock.patch.object(embeddings, "embed_config",
                               return_value=("k", "http://x", "bge-m3")), \
                mock.patch.object(embeddings, "embed_texts", fake_embed):
            result = self.store.backfill_embeddings()
            self.assertEqual(result["embedded"], 2)
            self.assertEqual(result["active"], 2)
            # 中文查询命中英文文档（关键词路无共同词，靠向量路）
            hits = self.store.search("视频理解模型")
            self.assertTrue(hits)
            self.assertIn("video", hits[0].content.lower())

    def test_backfill_without_config_is_graceful(self):
        with mock.patch.object(embeddings, "embed_config",
                               return_value=None):
            result = self.store.backfill_embeddings()
            self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
