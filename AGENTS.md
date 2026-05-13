# Novel Agent — 项目指南

> 本文件面向 AI Coding Agent。阅读前默认你对本项目一无所知。

---

## 项目概述

Novel Agent 是一个基于 **LangChain** 的自动写小说 Agent，核心能力包括：

1. 每本小说独立建项目目录。
2. 用统一长期记忆模块管理世界观、人物设定、章节大纲和已生成章节。
3. 用 **Milvus** 做 RAG，生成新章节时召回相关人物设定、历史大纲和历史正文片段。
4. 章节生成后自动更新世界观和人物状态，并回写到长期记忆。

长期记忆分为两部分：
- **世界观**：存为 markdown 文件（`memory/worldview.md`），方便人工查看和编辑。
- **向量记忆**：存到 Milvus，按小说项目初始化 3 个集合：
  - `characters`：人物设定与人物状态，人物名作为稳定索引。
  - `outlines`：用户输入的章节大纲，按章节号分块存储。
  - `chapters`：模型生成的完整章节，按章节号分块存储。

---

## 技术栈

- **语言**：Python >= 3.11
- **Web 框架**：FastAPI + Uvicorn
- **LLM 框架**：LangChain（`langchain-openai`、`langchain-core`、`langchain-text-splitters`）
- **向量数据库**：Milvus（通过 `pymilvus` + `langchain-milvus`）
- **Embedding**：HuggingFace（`sentence-transformers`）、OpenAI 或 Ollama
- **数据验证**：Pydantic v2
- **构建工具**：setuptools（`pyproject.toml` 配置）

---

## 目录结构

```text
src/novel_agent/          # 主包源码
  __init__.py
  api.py                  # FastAPI 服务入口与路由
  cli.py                  # 命令行入口（argparse 子命令）
  chains.py               # LangChain Prompt + LLM 调用链（检索规划、写作、记忆更新）
  config.py               # TOML 配置读取与环境变量解析
  embeddings.py           # Embedding 模型工厂（HuggingFace / OpenAI / Ollama）
  memory.py               # 长期记忆管理器（Milvus 向量操作 + 文件读写）
  schemas.py              # Pydantic 模型与数据结构定义
  service.py              # 业务服务层，编排 init / ingest / write 完整流程
  storage.py              # 本地文件系统抽象（小说目录、大纲、正文、manifest）

workspace/                # 小说项目工作区（每本小说一个子目录）
  <小说名>/
    meta.json
    memory/
      worldview.md
      vector_manifest.json
    outlines/
      ch001.txt
    chapters/
      ch001.md
    rag/
      milvus.db           # Milvus Lite 本地数据库（非 Windows）

pyproject.toml            # 项目元数据与依赖
novel_agent.toml          # 默认项目配置（可提交到仓库）
novel_agent.local.toml    # 本地覆盖配置（含密钥，不应提交）
novel_agent.example.toml  # 配置示例模板
```

---

## 构建与安装

项目使用 setuptools 构建，源码包位于 `src/novel_agent/`。

```bash
# 创建/激活 conda 环境后安装（推荐环境名 agent）
conda activate agent
pip install -e .
```

安装后会注册 CLI 命令 `novel-agent`。

---

## 配置方式

配置读取优先级（从高到低）：

1. 环境变量（如 `NOVEL_AGENT_MODEL`、`DEEPSEEK_API_KEY`、`NOVEL_AGENT_WORKSPACE`）
2. `novel_agent.local.toml`（本地覆盖，已被 .gitignore 忽略）
3. `novel_agent.toml`（默认配置，可提交）

TOML 分段说明：

- `[model]`：LLM 提供商、模型名、base_url、api_key、temperature、disable_env_proxy
- `[embedding]`：embedding 提供商（huggingface / openai / ollama）、模型名、维度、base_url
- `[milvus]`：Milvus 服务 URI 与 token
- `[rag]`：分块大小、重叠长度、历史大纲限制、检索 top-k 数量
- `[workspace]`：小说项目根目录 `root`

**安全提示**：`novel_agent.local.toml` 中存放了 API Key 等敏感信息，已被加入 `.gitignore`，请勿手动将其加入版本控制。

---

## 代码组织与模块职责

| 模块 | 职责 |
|------|------|
| `config.py` | 读取 TOML 配置并合并本地覆盖；提供类型安全的 getter 函数；支持通过环境变量覆盖任意配置项。 |
| `storage.py` | 纯本地文件 IO 抽象。负责小说目录初始化、`worldview.md`、大纲/正文文件、`vector_manifest.json` 的读写，以及章节排序工具函数。 |
| `embeddings.py` | 根据配置创建对应的 Embedding 模型实例（HuggingFace / OpenAI / Ollama）。 |
| `memory.py` | 长期记忆管理器。封装 Milvus 集合创建、文档分块、向量写入/删除/检索、人物精确召回、历史大纲格式化等操作。 |
| `schemas.py` | 所有 Pydantic / dataclass 定义：`CharacterProfile`、`RetrievalPlan`、`ChapterDraft`、`MemoryUpdate`、`RetrievedContext` 等。 |
| `chains.py` | 三条核心 LangChain 调用链：`plan_retrieval`（生成检索计划）、`write_chapter`（生成章节正文）、`update_memories`（更新世界观与人物）。 |
| `service.py` | 业务编排层。`NovelAgentService` 将 storage、memory、chains 组合，实现 `init_novel`、`ingest_outline`、`write_chapter` 完整流程。 |
| `cli.py` | 命令行接口。三个子命令：`init`、`ingest-outline`、`write-chapter`。通过 `build_init_service` / `build_full_service` 懒加载依赖。 |
| `api.py` | FastAPI 应用。暴露 `/health`、`/novels/init`、`/novels/ingest-outline`、`/novels/write-chapter` 四个端点。 |

---

## 运行时架构与数据流

### 1. 初始化小说项目

`init` -> `NovelAgentService.init_novel` -> `NovelStorage.init_novel` + `LongTermMemoryManager.init_project`

- 创建小说目录结构
- 初始化 `worldview.md` 模板
- 初始化 `vector_manifest.json`
- 在 Milvus 中创建 `characters`、`outlines`、`chapters` 三个集合

### 2. 存储章节大纲

`ingest-outline` -> `NovelAgentService.ingest_outline` -> `memory_manager.store_outline`

- 将大纲保存到 `outlines/{chapter_id}.txt`
- 将大纲文本分块后写入 Milvus `outlines` 集合
- 更新 `vector_manifest.json` 中的记录 ID 映射

### 3. 生成章节并自动更新长期记忆

`write-chapter` -> `NovelAgentService.write_chapter`

执行顺序如下：

1. `store_outline`：先把本章原始大纲写入长期记忆。
2. `load_worldview`：读取 `worldview.md`。
3. `_format_previous_outlines`：读取前几章原始大纲。
4. `chains.plan_retrieval`：用 LLM 生成检索计划（识别人物、生成查询）。
5. `_fetch_characters_by_name`：在 `characters` 集合里按人名精确召回人物设定。
6. `_retrieve_similar_chunks`：在 `outlines` 和 `chapters` 集合里做 RAG 相似度召回。
7. `chains.write_chapter`：结合所有上下文生成完整章节（结构化输出 `ChapterDraft`）。
8. `store_chapter`：保存章节正文到 `chapters/{chapter_id}.md`，并分块写入 Milvus `chapters` 集合。
9. `chains.update_memories`：让 LLM 根据本章内容输出新的世界观 markdown 和更新后的人物设定。
10. `save_worldview`：回写 `worldview.md`。
11. `upsert_characters`：将新增或状态变化的人物 upsert 到 `characters` 集合。

---

## 开发规范

- **代码风格**：项目未配置 Black / Ruff / mypy，但所有源文件均使用 `from __future__ import annotations`，类型注解覆盖率较高。
- **字符串与注释**：自然语言以中文为主（提示词、报错信息、文档）。
- **导入顺序**：标准库 -> 第三方库 -> 本项目模块。
- **路径处理**：统一使用 `pathlib.Path`，不直接使用字符串拼接路径。
- **异常处理**：CLI 和 API 均将异常捕获后转为用户可读错误信息（API 返回 HTTP 500，CLI 打印 `ERROR: ...`）。
- **懒加载**：`cli.py` 和 `api.py` 中的 `build_full_service` 采用局部 import 避免启动时加载全部依赖。

---

## 测试策略

**当前状态**：项目中尚无自动化测试（无 `tests/` 目录，无测试文件）。

如需添加测试，建议：
- 使用 `pytest` 作为测试框架。
- 对 `storage.py` 中的文件 IO 操作可使用 `tmp_path` fixture 做单元测试。
- 对 `config.py` 可构造临时 TOML 文件验证合并逻辑。
- 对 `service.py` 和 `chains.py` 建议用 `unittest.mock` Mock 掉 LLM 和 Milvus 依赖，做流程断言。

---

## 运行方式

### CLI

```bash
conda activate agent
export PYTHONPATH=src

# 初始化小说
python -m novel_agent.cli init "天幕之城"

# 存储大纲
python -m novel_agent.cli ingest-outline "天幕之城" --chapter-id ch001 --outline-file outline.txt

# 生成章节
python -m novel_agent.cli write-chapter "天幕之城" --chapter-id ch001 --outline-file outline.txt
```

### FastAPI 服务

```bash
uvicorn novel_agent.api:app --reload --app-dir src
```

接口：
- `GET /health`
- `POST /novels/init`
- `POST /novels/ingest-outline`
- `POST /novels/write-chapter`

---

## 安全与运维注意事项

1. **密钥管理**：API Key 只应存在于 `novel_agent.local.toml` 或环境变量中，不要写入 `novel_agent.toml`。
2. **Milvus 兼容性**：
   - Windows 上 **不支持** Milvus Lite 本地文件模式，必须配置远程 Milvus URI（如 `http://localhost:19530`）。
   - 非 Windows 环境若不配置 `milvus.uri`，默认使用每本小说目录下的 `rag/milvus.db`。
3. **代理环境**：若系统存在 HTTP 代理可能干扰 LLM 或 Embedding 请求，可在配置中设置 `disable_env_proxy = true`。
4. **Embedding 首次下载**：使用 HuggingFace embedding 时，`sentence-transformers` 会在首次使用时自动下载模型文件，需保证网络可达。
5. **向量维度一致性**：`embedding.dimension` 必须与所选模型实际输出维度一致，否则 Milvus 集合创建或写入会失败。

---

## 常用文件速查

| 文件 | 作用 |
|------|------|
| `pyproject.toml` | 项目依赖、版本、setuptools 配置 |
| `novel_agent.toml` | 默认运行时配置 |
| `novel_agent.local.toml` | 本地私有配置（被 git 忽略） |
| `src/novel_agent/config.py` | 所有配置的读取入口 |
| `src/novel_agent/service.py` | 核心业务编排，新增功能通常需要修改此处 |
| `src/novel_agent/chains.py` | 提示词模板和 LLM 链定义，修改生成逻辑时主要改这里 |
| `src/novel_agent/memory.py` | Milvus 与向量操作，修改 RAG 策略时主要改这里 |
| `src/novel_agent/storage.py` | 本地文件系统操作，修改目录结构时主要改这里 |
