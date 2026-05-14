# Novel Agent

一个基于 **LangChain** 的自动写小说 Agent，支持通过 CLI、FastAPI 或自然语言对话驱动长篇小说创作。核心能力包括：

1. **项目化管理**：每本小说独立目录，隔离世界观、大纲、正文与向量记忆。
2. **双轨长期记忆**：
   - **世界观**以 Markdown 文件保存，便于人工查看与编辑；
   - **人物、大纲、章节正文**以向量形式存入 Milvus，支持语义检索（RAG）。
3. **智能上下文召回**：生成章节前，自动召回相关人物设定、历史大纲与历史正文片段。
4. **记忆自更新**：章节生成后，自动更新世界观与人物状态，并回写到长期记忆。
5. **Plan & Execute 对话 Agent**：支持自然语言交互，自动识别“新建/切换小说、生成/修改/重生成章节”等意图。

---

## 目录

- [整体架构](#整体架构)
- [技术栈](#技术栈)
- [项目目录结构](#项目目录结构)
- [安装与配置](#安装与配置)
- [使用方式](#使用方式)
  - [CLI](#cli)
  - [对话模式](#对话模式)
  - [FastAPI 服务](#fastapi-服务)
- [生成章节时的数据流](#生成章节时的数据流)
- [配置说明](#配置说明)
- [Milvus 兼容性注意](#milvus-兼容性注意)

---

## 整体架构

```text
┌─────────────────────────────────────────────────────────────┐
│                      用户交互层                              │
│  CLI (novel-agent)  │  FastAPI (/novels/*)  │  对话 Agent   │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                    业务编排层 (service.py)                    │
│  NovelAgentService  ── 章节写作完整流程编排                   │
│  PlanAndExecuteNovelAgent ── 意图识别 + 计划执行              │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                    LLM 调用链 (chains.py)                     │
│  plan_retrieval ── 生成检索计划（人物、查询、重点）            │
│  write_chapter  ── 结合上下文写出完整章节                    │
│  update_memories ── 更新世界观与人物设定                     │
│  plan_user_request ── 自然语言意图理解与计划生成              │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   长期记忆管理 (memory.py)                    │
│  LongTermMemoryManager                                      │
│    ├─ 文件记忆：worldview.md（世界观 Markdown）              │
│    ├─ 向量记忆：Milvus 集合                                  │
│    │     ├─ characters（人物设定，按人名稳定索引）            │
│    │     ├─ outlines（章节大纲，按章节号分块）                │
│    │     └─ chapters（章节正文，按章节号分块）                │
│    └─ 向量操作：写入 / 删除 / 相似度召回 / 精确召回           │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                    本地存储 (storage.py)                      │
│  NovelStorage ── 目录初始化、文件读写、manifest 管理           │
└─────────────────────────────────────────────────────────────┘
```

---

## 技术栈

| 领域 | 依赖 |
|------|------|
| 语言 | Python >= 3.11 |
| Web 框架 | FastAPI + Uvicorn |
| LLM 框架 | LangChain (`langchain-openai`, `langchain-core`) |
| 向量数据库 | Milvus（`pymilvus` + `langchain-milvus`） |
| Embedding | HuggingFace / OpenAI / Ollama |
| 数据验证 | Pydantic v2 |
| 构建 | setuptools |

---

## 项目目录结构

```text
workspace/
  <小说名>/
    meta.json
    memory/
      worldview.md           # 世界观 Markdown（人工可编辑）
      vector_manifest.json   # 向量记录 ID 映射（用于更新/替换）
    outlines/
      ch001.txt              # 原始章节大纲
    chapters/
      ch001.md               # 生成的章节正文
    rag/
      milvus.db              # Milvus Lite 本地数据库（非 Windows）
```

---

## 安装与配置

### 1. 安装依赖

```bash
conda create -n agent python=3.11
conda activate agent
pip install -e .
```

### 2. 配置

项目读取配置的优先级（从高到低）：

1. 环境变量（如 `NOVEL_AGENT_MODEL`、`DEEPSEEK_API_KEY`）
2. `novel_agent.local.toml`（本地私有配置，已加入 `.gitignore`）
3. `novel_agent.toml`（默认配置，可提交到仓库）

复制示例并修改：

```bash
cp novel_agent.example.toml novel_agent.local.toml
# 编辑 novel_agent.local.toml，填入你的 API Key 与 Milvus 地址
```

最小可运行配置示例：

```toml
[model]
provider = "deepseek"
name = "deepseek-v4-flash"
base_url = "https://api.deepseek.com"
api_key = "你的 API Key"
temperature = 0.7

[embedding]
provider = "huggingface"
model = "sentence-transformers/all-MiniLM-L6-v2"
dimension = 384

[milvus]
uri = "http://localhost:19530"
token = ""

[rag]
chunk_size = 900
chunk_overlap = 150
outline_history_limit = 3
outline_retrieval_k = 4
chapter_retrieval_k = 6

[workspace]
root = "D:\\code\\novel_agent\\workspace"
```

> **Embedding 说明**：DeepSeek 目前未公开 Embedding 接口，默认使用 HuggingFace 本地模型 `all-MiniLM-L6-v2`（输出维度 384），首次使用会自动下载模型文件。

---

## 使用方式

### CLI

```bash
export PYTHONPATH=src

# 1. 初始化小说项目
python -m novel_agent.cli init "天幕之城"

# 2. 存储章节大纲
python -m novel_agent.cli ingest-outline "天幕之城" \
  --chapter-id ch001 --outline-file outline.txt

# 3. 生成章节（自动召回上下文、更新世界观与人物）
python -m novel_agent.cli write-chapter "天幕之城" \
  --chapter-id ch001 --outline-file outline.txt
```

### 对话模式

支持自然语言连续对话，Agent 会自动识别意图：

```bash
python -m novel_agent.cli chat
```

示例对话：

```
you> 新建一个小说《我的一生》
agent> 创建成功，当前正在编写《我的一生》。

you> 第一章：主角初到异乡，误入禁地
agent> 小说《我的一生》ch001生成成功：
       ...（章节正文）...
       是否需要重新生成？

you> 需要
agent> 重新生成成功：
       ...（新正文）...
       是否需要重新生成？

you> 不用了
agent> 好的，《我的一生》ch001已通过。

you> 当前状态
agent> 当前小说：我的一生；待确认章节：无。
```

### FastAPI 服务

```bash
uvicorn novel_agent.api:app --reload --app-dir src
```

接口列表：

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| POST | `/novels/init` | 初始化小说 |
| POST | `/novels/ingest-outline` | 存储章节大纲 |
| POST | `/novels/write-chapter` | 生成章节 |
| POST | `/agent/execute` | 自然语言对话 Agent |

示例：

```bash
curl -X POST "http://127.0.0.1:8000/novels/init" \
  -H "Content-Type: application/json" \
  -d '{"novel_name":"天幕之城"}'

curl -X POST "http://127.0.0.1:8000/novels/write-chapter" \
  -H "Content-Type: application/json" \
  -d '{"novel_name":"天幕之城","chapter_id":"ch001","outline":"主角初到天幕之城，结识女主，并发现城市夜晚会停止时间。"}'
```

---

## 生成章节时的数据流

调用 `write-chapter` 时，系统按以下顺序执行：

1. **存储大纲**：将本章原始大纲写入 `outlines/{chapter_id}.txt`，并分块存入 Milvus `outlines` 集合。
2. **读取世界观**：加载 `memory/worldview.md`。
3. **读取历史大纲**：加载最近 `outline_history_limit` 章的原始大纲。
4. **生成检索计划**（`chains.plan_retrieval`）：LLM 识别本章涉及的人物、生成检索查询、提炼写作重点。
5. **精确召回人物**（`memory._fetch_characters_by_name`）：按人名在 `characters` 集合中精确取出人物设定。
6. **相似度召回**（`memory._retrieve_similar_chunks`）：
   - 在 `outlines` 集合中召回相关历史大纲片段；
   - 在 `chapters` 集合中召回相关历史正文片段。
7. **写作**（`chains.write_chapter`）：综合所有上下文，生成完整章节（结构化输出 `ChapterDraft`）。
8. **存储章节**：保存正文到 `chapters/{chapter_id}.md`，并分块存入 Milvus `chapters` 集合。
9. **更新记忆**（`chains.update_memories`）：LLM 输出更新后的世界观 Markdown 与变化人物列表。
10. **回写长期记忆**：
    - 保存新的 `worldview.md`；
    - 将变化人物 upsert 到 `characters` 集合（按人名稳定索引，覆盖旧记录）。

> **上下文溢出保护**：如果完整上下文导致 token 超限，会自动降级到 `_write_chapter_compact_context`，精简各片段长度后重试。

---

## 配置说明

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `model.name` | LLM 模型名 | `deepseek-v4-flash` |
| `model.base_url` | LLM API Base URL | — |
| `model.api_key` | LLM API Key | — |
| `model.temperature` | 采样温度 | `0.7` |
| `embedding.provider` | Embedding 提供商 | `huggingface` |
| `embedding.model` | Embedding 模型名 | `sentence-transformers/all-MiniLM-L6-v2` |
| `embedding.dimension` | 向量维度 | `384` |
| `milvus.uri` | Milvus 服务地址 | — |
| `rag.chunk_size` | 分块大小 | `900` |
| `rag.chunk_overlap` | 分块重叠 | `150` |
| `rag.outline_history_limit` | 历史大纲保留数 | `3` |
| `rag.outline_retrieval_k` | 大纲召回 top-k | `4` |
| `rag.chapter_retrieval_k` | 章节召回 top-k | `6` |
| `workspace.root` | 小说工作区根目录 | `./workspace` |

---

## Milvus 兼容性注意

- **Windows**：Milvus Lite 本地文件模式**不支持** Windows，必须在 `novel_agent.local.toml` 中显式配置远程 Milvus URI（如 `http://localhost:19530`）。
- **Linux / macOS**：若不配置 `milvus.uri`，默认使用每本小说目录下的 `rag/milvus.db`（Milvus Lite）。
- 向量维度（`embedding.dimension`）必须与所选模型实际输出维度一致，否则集合创建或写入会失败。

---

## 开发与扩展

- **新增写作风格/提示词**：修改 `chains.py` 中的 PromptTemplate。
- **调整 RAG 策略**：修改 `memory.py` 中的 `_retrieve_similar_chunks` 或 `build_retrieved_context`。
- **修改目录结构**：修改 `storage.py` 中的 `NovelStorage`。
- **添加测试**：项目目前暂无自动化测试，建议使用 `pytest` + `tmp_path` 对 `storage.py` 和 `config.py` 做单元测试，使用 `unittest.mock` Mock LLM 与 Milvus 对 `service.py` 做流程断言。
