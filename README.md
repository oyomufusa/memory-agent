# 多粒度记忆增强的知识管理智能体

毕业设计 + 求职作品，一条主线。核心机制（多粒度记忆、冲突/时效管理、
记忆决策存档与回放、消融评测）全部手写，不依赖现成记忆框架。

## 当前进度：阶段 4 提炼接入与评测集（第四步）

- 记忆提炼接入对话：`python -m agent.cli --extract "我平时都喝美式"`，对话后提炼兜底捞模型没主动保存的事实（已保存的不重复提炼），决策记入事件存档。
- 已知答案评测集（`evals/scenarios.json`，dev 5 条 + holdout 3 条）：先给事实、再改说法、最后提问，判当前事实准确率与旧事实误报率。`python -m agent.cli --eval` 同一套场景对比开/关冲突裁决（消融），`--split holdout` 只在报最终数字时跑。
- 事件存档：用户消息、工具调用/结果、回答、记忆决策按序落 `events` 表，只追加不修改。
- 策略回放（`src/agent/replay.py`）：抽出全部保存决策在新库重跑，对比开/关冲突裁决的最终有效事实。`python -m agent.cli --events` 看存档，`--replay` 看对比。

- 手写 Agent 循环（`src/agent/loop.py`）：模型决定调工具 → 执行 → 结果回喂 → 回答，每步记 trace。
- 工具（`src/agent/tools.py`）：`save_knowledge` / `search_knowledge` / `memory_history`，出错回喂给模型修正。
- 记忆存储与冲突裁决（`src/agent/store.py`）：SQLite，每条带层级/来源/状态/版本/有效期/事实键 key。同一 key 新说法让旧条目失效保留（superseded）、版本 +1；内容相同判重复；检索只命中有效版本，历史可查。
- 记忆提炼（`src/agent/extract.py`）：对话后提炼值得长期记的事实，逐条走冲突裁决并返回决策记录。
- 相关开源项目对照见 `docs/related-projects.md`。
- 模型层（`src/agent/model.py`）：假模型（离线测试）+ OpenAI 兼容接口（DeepSeek），标准库实现，无 SDK。
- 服务层（`src/agent/app.py`）：FastAPI 最小版 `/health`、`/chat`、`/memories`。

## 运行（Windows PowerShell，项目根目录）

离线演示，不需要 key，核心代码零依赖：

```powershell
$env:PYTHONPATH = "src"
python -m agent.cli --fake
python -m unittest discover -s tests -v
```

真模型对话：复制 `.env.example` 为 `.env`，填入自己的 DeepSeek key 后：

```powershell
$env:PYTHONPATH = "src"
python -m agent.cli "记住：我12月考六级"
python -m agent.cli "我什么时候考六级？"
```

Web 单页前端（需先 `pip install -r requirements.txt`，约几十 MB）：

```powershell
uvicorn agent.app:app --app-dir src --port 8000
```

浏览器打开 http://127.0.0.1:8000 ，左边对话，右边记忆/事件存档/策略回放三页签，
点记忆的 key 看版本历史。右上角「导入文件」可上传 PDF/Word/txt/md，
自动按标题拆知识点存入知识层；重新导入同名文件时旧知识点整批失效。

命令行导入：

```powershell
python -m agent.cli --import D:\笔记.pdf D:\讲义.docx
```

## 约定

- API key 只放 `.env`，不进代码、不进仓库（`.gitignore` 已排除）。
- 数据默认落 `data/memory.db`，重启不丢。
