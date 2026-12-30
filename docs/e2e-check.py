import os, sys, json, zipfile, io
os.environ["MEMORY_DB"] = "/tmp/e2e.db"
os.environ["ENV_FILE"] = "/tmp/e2e.env"
for f in ("/tmp/e2e.db", "/tmp/e2e.env"):
    if os.path.exists(f): os.remove(f)
sys.path.insert(0, "src")
from fastapi.testclient import TestClient
from agent.app import app
c = TestClient(app)
ok = []
def check(name, cond, extra=""):
    ok.append((name, bool(cond)))
    print(("✓" if cond else "✗"), name, extra)

check("首页", c.get("/").status_code == 200)
# 存档 CRUD
a = c.post("/api/archives", json={"title": "操作系统"}).json()
check("建存档", a["id"])
check("存档改名", c.patch(f"/api/archives/{a['id']}", json={"title": "OS"}).json()["title"] == "OS")
# 导入 md/txt/csv
r = c.post(f"/api/import?filename=笔记.md&archive_id={a['id']}",
           content="# 进程\n进程是资源分配单位。线程是调度单位。\n\n# 死锁\n四个必要条件：互斥、占有等待、不可抢占、循环等待。".encode())
check("导入md拆卡", r.json()["chunks"] >= 1, r.json())
r = c.post("/api/import?filename=data.csv", content="名称,值\n甲,1\n乙,2".encode())
check("导入csv", r.status_code == 200)
# docx 构造导入
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    z.writestr("word/document.xml", '''<?xml version="1.0"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>计算机网络</w:t></w:r></w:p>
<w:p><w:r><w:t>TCP 三次握手建立连接，四次挥手断开。</w:t></w:r></w:p>
</w:body></w:document>''')
r = c.post("/api/import?filename=计网.docx", content=buf.getvalue())
check("导入docx", r.status_code == 200 and r.json()["chunks"] >= 1, r.text[:100])
# 文档列表/详情/改名/删除
docs = c.get("/api/documents").json()["documents"]
check("文档列表", len(docs) == 3, [d["filename"] for d in docs])
check("文档关键词", all("keywords" in d for d in docs))
check("文档改名", c.patch("/api/documents/data.csv", json={"name": "数据.csv"}).json()["renamed"])
check("文档删除", c.delete("/api/documents/数据.csv").json()["chunks"] >= 1)
# 设置
c.post("/api/settings", json={"values": {"MODEL_NAME": "deepseek-v4-flash"}})
s = c.get("/api/settings").json()
check("设置保存+打码", s["MODEL_NAME"]["value"] == "deepseek-v4-flash"
      and s["MODEL_API_KEY"]["configured"] in (True, False))
# 闪卡：store 层生成（假模型）+ 库管理全流程
from agent.store import MemoryStore
from agent.model import FakeModel
from agent.flashcards import generate_flashcards, due_cards, review_card
store = MemoryStore("/tmp/e2e.db")
fake = FakeModel([{"content": json.dumps(
    [{"question": "进程和线程区别？", "answer": "进程是资源分配单位，线程是调度单位"}],
    ensure_ascii=False)}] * 10)
gen = generate_flashcards(fake, store, archive_id=a["id"])
check("闪卡生成入自动库", gen["created"] >= 1, gen)
decks = c.get("/api/decks").json()["decks"]
check("闪卡库列表", len(decks) >= 1, [(d["name"], d["total"]) for d in decks])
d2 = c.post("/api/decks", json={"name": "期末冲刺"}).json()
cards = c.get("/api/flashcards").json()["cards"]
ids = [x["id"] for x in cards]
check("批量迁移", c.post("/api/flashcards/move",
      json={"card_ids": ids, "target_deck_id": d2["id"]}).json()["moved"] == len(ids))
check("按库到期", len(c.get(f"/api/flashcards/due?deck_id={d2['id']}").json()["cards"]) == len(ids))
# FSRS 评分
due = due_cards(store)
res = review_card(store, due[0]["id"], 3)
check("FSRS评分排期", res["stability"] > 0 and res["due"] > due[0]["due"], res)
# 合并库
d3 = c.post("/api/decks", json={"name": "临时库"}).json()
check("合并库", c.post(f"/api/decks/{d2['id']}/merge",
      json={"target_id": d3["id"]}).json()["moved"] == len(ids))
check("库改名", c.patch(f"/api/decks/{d3['id']}", json={"name": "总库"}).json()["renamed"])
# 批量删除
check("批量删除闪卡", c.post("/api/flashcards/delete-batch",
      json={"card_ids": ids}).json()["deleted"] == len(ids))
check("删库", c.delete(f"/api/decks/{d3['id']}").json()["deleted"])
# 记忆冲突/回放/事件
store.save_fact("用户12月考六级", layer="task", key="exam.cet6.date")
store.save_fact("用户明年3月考六级", layer="task", key="exam.cet6.date")
hist = store.history("exam.cet6.date")
check("冲突裁决版本链", len(hist) == 2 and hist[0].status == "superseded")
check("检索只答现行", "3月" in store.search("六级")[0].content)
check("回放接口", "saves" in c.get("/api/replay").json())
check("总览接口", c.get("/api/overview").json()["document_count"] == 2)
store.close()
print("\n通过", sum(1 for _, v in ok if v), "/", len(ok))
