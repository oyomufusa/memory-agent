# 多粒度记忆增强的知识管理智能体

毕业设计 + 求职作品，一条主线。核心机制（多粒度记忆、冲突裁决、key 规范化、
记忆决策存档与回放、消融评测）全部手写，不依赖现成记忆框架（LangChain / MemGPT 等）。
核心代码零依赖（仅标准库），服务层用 FastAPI，PDF 解析用 pypdf。

## 功能总览

### 核心机制
- **四层记忆**：会话 / 知识 / 任务 / 偏好，每条带来源、版本、有效期、事实键 key。
- **冲突裁决**：同一 key 出现新说法时，旧条目自动失效（superseded）但保留可查，
  新条目 version+1 生效；内容相同判重复不重复存；检索只命中有效版本，历史可查（v1→v2→v3）。
- **key 规范化**：模型自创相近 key（如 `preference.coffee` 与 `preference.coffee.drink`）
  时自动归一归并，防止冲突漏检。
- **事件存档**：用户消息、工具调用/结果、回答、记忆决策按序落 `events` 表，只追加不修改。
- **策略回放**：抽出全部保存决策在新库重跑，对比「开 / 关冲突裁决」的最终有效事实。
- **消融评测**：已知答案场景集（dev 5 条 + holdout 3 条），开裁决 5/5 vs 关裁决 4/5（开发集基线）。
- **矛盾检测**：同主题多键并存（key 漂移嫌疑）、内容高度重叠自动上报。
- **引用来源**：回答依据的检索结果带 `记忆#id` 来源。

### 资料管理
- 对话即资料存档：自动生成标题 / 摘要 / 标签（规则版 + 可选 LLM 生成）。
- 导入 PDF / Word / txt / md / csv / log，自动按标题拆知识点卡片
  （带关键词标签、短预览）；Word 用标准库 zip+XML 解析，零依赖。
- GitHub 链接导入：仓库或单文件，raw / jsDelivr / ghfast 镜像三通道，可选 Token 提额。
- 文档库卡片墙：搜索、改名、删除、详情看全部版本（失效版置灰）。
- 知识图谱：节点=有效记忆，边=同存档 / 同主题 / 共享关键词，可拖拽、缩放、点选看关系、右键改删节点。
- 混合检索：关键词 + 字符 n-gram TF-IDF 余弦，语义相近也能召回。

### 学习复习
- 闪卡按对话分组成「闪卡库」，增删改查 + 手动加卡 + 批量删除。
- AI 从资料自动生成闪卡（选对应对话 / 文档）。
- 手写 FSRS-5 间隔重复算法，四档评分（忘了/困难/良好/简单）带下次间隔预览。

### 事务提醒
- 任务列表增删勾选；对话里说「提醒我」自动建任务，改计划自动同步（update_task）。
- 到点横幅 + 响铃：铃声 / 音量 / 提前量 / 重复次数可调，稍后 5 分钟贪睡，浏览器通知。

### 交互
- Claude 式简洁界面，首页数据可点进、随删除同步。
- 拖文件 / 粘贴文件进输入框导入，`/` 斜杠命令，`@文档` 引用，Esc 中断，↑↓ 输入历史。
- 消息复制 / 编辑重发 / 重试（图标），Markdown 渲染 + 代码块复制。
- 全站自定义弹窗（无浏览器原生对话框），所有文件类对象可删可改。

### 工程化
- 设置页填 API Key / GitHub Token（写 .env，密钥不回显）。
- 数据导出 / 导入 JSON；MCP Server（外部智能体可读写记忆库）。
- 56 个单元测试 + Ruff 检查 + CI + 端到端脚本 + Playwright 截图脚本。
- 零依赖核心：只用标准库 + FastAPI / pypdf。

## 项目结构

- `src/agent/store.py` — SQLite 存储 + 冲突裁决 + 事件存档
- `src/agent/loop.py` — 手写 Agent 循环（工具调用 / 结果回喂）
- `src/agent/tools.py` — 工具定义与执行
- `src/agent/extract.py` — 对话后记忆提炼兜底
- `src/agent/evaluate.py` / `replay.py` — 消融评测 / 策略回放
- `src/agent/ingest.py` / `github_import.py` — 文档 / GitHub 导入
- `src/agent/retrieval.py` / `keywords.py` — 混合检索 / 关键词提取
- `src/agent/fsrs.py` / `flashcards.py` — FSRS-5 / 闪卡生成
- `src/agent/model.py` — 假模型 + OpenAI 兼容接口（标准库，无 SDK）
- `src/agent/app.py` — FastAPI 服务层
- `src/agent/mcp_server.py` — MCP Server（JSON-RPC over stdio）
- `src/agent/static/index.html` — 单页前端

## 运行（Windows PowerShell，项目根目录）

离线演示，不需要 key，核心代码零依赖：

```powershell
$env:PYTHONPATH = "src"
python -m agent.cli --fake
python -m unittest discover -s tests -v
```

真模型对话：复制 `.env.example` 为 `.env`，填入 DeepSeek key 后：

```powershell
$env:PYTHONPATH = "src"
python -m agent.cli "记住：我12月考六级"
python -m agent.cli "我什么时候考六级？"
```

评测（真模型，费少量额度）：`python -m agent.cli --eval`，开/关冲突裁决对比。

Web 单页前端（先 `pip install -r requirements.txt`）：

```powershell
uvicorn agent.app:app --app-dir src --port 8000
```

浏览器打开 http://127.0.0.1:8000 ，左侧导航进入文档库 / 图谱 / 复习 / 事务 / 设置。

## 评测与消融

`evals/scenarios.json` 是已知答案评测集（dev 5 条调参，holdout 3 条只报最终数字）。
每条场景「给事实 → 改说法 → 提问」，判当前事实准确率与旧事实误报率。
`docs/eval-log.md` 记录每次真模型评测的原始数字与失败分析，论文实验章节可直接引用。

## 约定

- API key 只放 `.env`，不进代码、不进仓库（`.gitignore` 已排除）。
- 数据默认落 `data/memory.db`，重启不丢，同样已被 gitignore。
