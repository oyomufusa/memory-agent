import io
import unittest

from agent.ingest import IngestError, import_document, split_knowledge_points
from agent.store import MemoryStore

SAMPLE = """# 第一章 进程管理
进程是程序的一次执行过程。进程控制块 PCB 记录进程状态。

进程有就绪、运行、阻塞三种基本状态，状态之间可以转换。

# 第二章 内存管理
分页存储把逻辑地址分成页号和页内偏移。页表记录页框号。
"""


class IngestTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(":memory:")
        self.addCleanup(self.store.close)

    def test_split_by_heading(self):
        points = split_knowledge_points(SAMPLE)
        self.assertEqual([p["title"] for p in points],
                         ["第一章 进程管理", "第二章 内存管理"])
        self.assertIn("PCB", points[0]["content"])

    def test_import_txt_archives_and_searchable(self):
        report = import_document(self.store, "操作系统笔记.md",
                                 SAMPLE.encode("utf-8"))
        self.assertEqual(report["chunks"], 2)
        hits = self.store.search("页表")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].layer, "knowledge")
        self.assertTrue(hits[0].key.startswith("doc."))
        self.assertEqual(len(self.store.list_documents()), 1)

    def test_reimport_replaces_old_chunks(self):
        import_document(self.store, "笔记.md", SAMPLE.encode("utf-8"))
        changed = SAMPLE.replace("三种基本状态", "五种基本状态")
        report = import_document(self.store, "笔记.md", changed.encode("utf-8"))
        self.assertEqual(report["replaced"], 2)
        hits = self.store.search("五种基本状态")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].version, 2)
        # 混合检索可能召回语义相近的新版，但绝不能返回已失效的旧版
        for hit in self.store.search("三种基本状态"):
            self.assertNotIn("三种基本状态", hit.content)
            self.assertEqual(hit.status, "active")
        # 文档列表按文件名去重，只展示最新一版
        docs = self.store.list_documents()
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["active_chunks"], 2)

    def test_unsupported_type(self):
        with self.assertRaises(IngestError):
            import_document(self.store, "x.exe", b"MZ")

    def test_docx_import(self):
        try:
            import docx
        except ImportError:
            self.skipTest("python-docx 未安装")
        doc = docx.Document()
        doc.add_heading("光合作用", level=1)
        doc.add_paragraph("光合作用把光能转化为化学能，发生在叶绿体中。")
        buf = io.BytesIO()
        doc.save(buf)
        report = import_document(self.store, "生物.docx", buf.getvalue())
        self.assertEqual(report["chunks"], 1)
        self.assertIn("叶绿体", self.store.search("叶绿体")[0].content)

    def test_pdf_import(self):
        try:
            from pypdf import PdfWriter
        except ImportError:
            self.skipTest("pypdf 未安装")
        # 用最简方式造一个带文字的 PDF：借 pypdf 写空白页不够，
        # 这里只验证解析入口不崩（无文字应报 IngestError）。
        writer = PdfWriter()
        writer.add_blank_page(200, 200)
        buf = io.BytesIO()
        writer.write(buf)
        with self.assertRaises(IngestError):
            import_document(self.store, "空白.pdf", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
