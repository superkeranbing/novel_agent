# Novel Agent

一个基于 LangChain 的自动写小说 Agent，核心能力是：

1. 每本小说独立建项目目录。
2. 用统一长期记忆模块管理世界观、人物设定、章节大纲和已生成章节。
3. 用 Milvus 做 RAG，生成新章节时召回相关人物设定、历史大纲和历史正文片段。
4. 章节生成后自动更新世界观和人物状态，并回写到长期记忆。

## 架构概览

长期记忆分成两部分：

- 世界观：存成 markdown 文件
- 向量记忆：存到 Milvus

Milvus 中按小说项目初始化 3 个集合：

- `characters`：人物设定与人物状态，人物名作为稳定索引
- `outlines`：用户输入的章节大纲，按章节号分块存储
- `chapters`：模型生成的完整章节，按章节号分块存储

生成某章时的上下文来源：

1. 当前章节大纲
2. 世界观 markdown
3. 历史章节大纲
4. 通过人物名精确召回的人物设定
5. 通过 RAG 召回的相关历史大纲片段
6. 通过 RAG 召回的相关历史章节正文片段

## 目录结构

```text
workspace/
  天幕之城/
    meta.json
    memory/
      worldview.md
      vector_manifest.json
    outlines/
      ch001.txt
    chapters/
      ch001.md
    rag/
      milvus.db
```

## 依赖安装

在 `agent` conda 环境中执行：

```bash
pip install -e .
```

主要依赖包括：

- `langchain-openai`
- `langchain-milvus`
- `langchain-text-splitters`
- `langchain-huggingface`
- `pymilvus`
- `sentence-transformers`

## 配置方式

默认读取：

- 项目配置：`novel_agent.toml`
- 本地覆盖：`novel_agent.local.toml`

推荐把私密信息写到 `novel_agent.local.toml`，不要提交到仓库。

可以参考 [novel_agent.example.toml](/D:/code/novel_agent/novel_agent.example.toml)。
本地实际运行建议使用 [novel_agent.local.toml](/D:/code/novel_agent/novel_agent.local.toml)。

### 示例配置

```toml
[model]
provider = "deepseek"
name = "deepseek-v4-flash"
base_url = "https://api.deepseek.com"
api_key = "请改成你的 DeepSeek Key"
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

说明：

- DeepSeek 官方目前公开文档主打聊天接口，没有公开的 embedding endpoint，所以这里默认用本地 HuggingFace embedding 模型。
- `sentence-transformers/all-MiniLM-L6-v2` 的输出维度是 384。
- 如果不配置 `milvus.uri`，程序会尝试使用每本小说目录下的 `rag/milvus.db` 作为 Milvus Lite 本地数据库。
- 但 Milvus Lite 官方当前不支持 Windows 本地文件模式；在 Windows 上请显式配置一个可访问的 Milvus 服务地址。

## 使用方式

先进入项目根目录：

```bash
conda activate agent
$env:PYTHONPATH='src'
```

### 1. 初始化小说项目

```bash
python -m novel_agent.cli init "天幕之城"
```

这一步会：

- 创建小说目录
- 初始化 `worldview.md`
- 初始化 Milvus Lite 数据库文件
- 初始化 `characters` / `outlines` / `chapters` 三个集合

## FastAPI 服务

现在也可以直接启动 API 服务：

```bash
uvicorn novel_agent.api:app --reload --app-dir src
```

接口包括：

- `GET /health`
- `POST /novels/init`
- `POST /novels/ingest-outline`
- `POST /novels/write-chapter`

示例：

```bash
curl -X POST "http://127.0.0.1:8000/novels/init" ^
  -H "Content-Type: application/json" ^
  -d "{\"novel_name\":\"天幕之城\"}"
```

```bash
curl -X POST "http://127.0.0.1:8000/novels/write-chapter" ^
  -H "Content-Type: application/json" ^
  -d "{\"novel_name\":\"天幕之城\",\"chapter_id\":\"ch001\",\"outline\":\"主角初到天幕之城，结识女主，并发现城市夜晚会停止时间。\"}"
```

### 2. 存储章节大纲

```bash
python -m novel_agent.cli ingest-outline "天幕之城" --chapter-id ch001 --outline-file outline.txt
```

这一步会：

- 保存原始大纲到 `outlines/ch001.txt`
- 将原始大纲分块写入 Milvus 的 `outlines` 集合

### 3. 生成章节并自动更新长期记忆

```bash
python -m novel_agent.cli write-chapter "天幕之城" --chapter-id ch001 --outline-file outline.txt
```

这一步会按下面的顺序执行：

1. 先把本章原始大纲写入长期记忆
2. 读取 `worldview.md`
3. 读取前几章原始大纲
4. 用 LangChain 生成检索计划
5. 在人物集合里按人名精确召回人物设定
6. 在历史大纲集合和历史章节集合里做 RAG 召回
7. 结合所有上下文生成完整章节
8. 自动更新 `worldview.md`
9. 把新增或状态变化的人物 upsert 到人物集合
10. 把本章完整正文分块写入 `chapters` 集合

## 当前实现的重点

- 世界观长期记忆是 markdown 文件，方便人工查看和编辑
- 人物设定、历史大纲、历史正文都进入 Milvus，便于后续 RAG
- 人物设定是“按人物名稳定索引”的 upsert 方式
- 章节大纲和章节正文是“按章节号 + chunk 序号”的分块存储方式
- 第二章开始会召回：
  - 已知人物设定
  - 相关历史章节内容
  - 相关历史章节大纲
  - 最近几章的大纲历史

## 注意

- 第一次使用本地 HuggingFace embedding 模型时，`sentence-transformers` 可能需要下载模型文件。
- 如果你要连接远端 Milvus，把 `milvus.uri` 和 `milvus.token` 配到本地覆盖配置里即可。
- 在非 Windows 环境下，如果不配 `milvus.uri`，默认会使用每本小说目录下的 `rag/milvus.db`，也就是 Milvus Lite 本地文件模式。
- 在 Windows 环境下，请务必在 `novel_agent.local.toml` 里显式配置 `milvus.uri`，因为 Milvus Lite 本地文件模式当前不支持 Windows。
