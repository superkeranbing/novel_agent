# Novel Agent Runtime 北极星文档

## 1. 北极星目标

Novel Agent 的运行时应从“每次请求临时创建完整 Agent 栈”演进为“长期驻留的应用运行时 + 轻量会话状态 + 可观测的流式执行”。

最终用户体验目标：

- 用户打开前端后，可以像和一个持续在线的小说写作助手对话。
- 同一个 `session_id` 下，当前小说、待确认章节、上下文状态稳定延续。
- 每次提问不重复加载 Embedding、Milvus、LLM client 等重资源。
- 前端通过 SSE 持续看到处理进度和回复内容。
- 后续可以自然升级到 LLM token 级流式输出，而不是只在业务完成后分块推送。

工程目标：

- 重资源进程级复用。
- 会话状态仍以文件或可替换存储持久化。
- API 层、运行时层、业务编排层职责清晰。
- 失败可恢复，状态不被半成品写坏。
- 测试覆盖不依赖真实 LLM/Milvus 的关键路径。

## 2. 当前问题

当前请求路径大致是：

```text
前端请求
-> /agent/execute 或 /agent/execute-stream
-> build_agent(session_id)
-> build_full_service()
-> build_embeddings()
-> LongTermMemoryManager(...)
-> NovelChains(...)
-> PlanAndExecuteNovelAgent(...)
-> handle_user_input(...)
```

这意味着每次用户提问都会重新创建：

- `NovelStorage`
- Embedding 模型实例
- `LongTermMemoryManager`
- `NovelChains`
- `PlanAndExecuteNovelAgent`

虽然 `session_id` 对应的会话状态会从 `workspace/.agent_session.<session_id>.json` 恢复，但对象层面的运行时状态没有复用。

直接后果：

- 请求延迟高，尤其是 HuggingFace Embedding 首次加载或重复初始化时。
- 后端资源浪费，多个并发请求可能重复建立 Milvus/LLM 相关对象。
- SSE 只是传输层流式，业务仍是“执行完成后再分块输出”。
- 未来如果要加缓存、任务队列、取消生成、实时 token 输出，会被当前结构卡住。

## 3. 设计原则

### 3.1 重资源常驻

Embedding、LLM client、Milvus manager、全局 service 不应按请求反复创建。

推荐抽象：

```text
AppRuntime
  - storage: NovelStorage
  - embeddings
  - memory_manager: LongTermMemoryManager
  - chains: NovelChains
  - workflow: NovelAgentService
  - session_registry: AgentSessionRegistry
```

### 3.2 会话轻量化

`PlanAndExecuteNovelAgent` 可以保持轻量，按请求创建也可以接受；真正要避免重复创建的是底层重依赖。

会话状态继续由 `NovelStorage.load_session_state(session_id)` 与 `save_session_state(...)` 管理，后续可替换为 SQLite、Redis 或数据库。

### 3.3 API 不直接组装重依赖

API 层只负责：

- 参数校验。
- 调用 runtime。
- 将结果转成 JSON 或 SSE。
- 统一异常处理。

API 层不应直接反复调用 `build_full_service()`。

### 3.4 流式先协议稳定，再逐步深化

SSE 协议先稳定下来：

```text
event: status
data: {"message": "..."}

event: chunk
data: {"text": "..."}

event: session
data: {...}

event: plan
data: {...}

event: error
data: {"detail": "..."}

event: done
data: {"ok": true}
```

第一阶段可以业务完成后分块输出。

第二阶段再把 `chains.py` 改成 LangChain streaming，让 `chunk` 对应真实 token 或文本增量。

### 3.5 显式生命周期

运行时需要有清晰生命周期：

- 应用启动时懒初始化或预热。
- 配置变化后可以重建 runtime。
- 测试中可以注入 fake runtime。
- 未来支持关闭连接、释放资源。

## 4. 目标架构

```text
FastAPI app
  |
  |-- get_runtime()
  |     |
  |     |-- AppRuntime singleton
  |           |
  |           |-- NovelStorage
  |           |-- Embeddings
  |           |-- LongTermMemoryManager
  |           |-- NovelChains
  |           |-- NovelAgentService
  |
  |-- /agent/execute
  |     |
  |     |-- runtime.execute(message, session_id)
  |
  |-- /agent/execute-stream
        |
        |-- runtime.stream_execute(message, session_id)
              |
              |-- yield status
              |-- execute plan/write/update
              |-- yield chunk/session/plan/done
```

建议新增模块：

```text
src/novel_agent/runtime.py
```

核心对象：

```python
class AppRuntime:
    def __init__(self, storage, workflow):
        self.storage = storage
        self.workflow = workflow

    def agent(self, session_id: str) -> PlanAndExecuteNovelAgent:
        return PlanAndExecuteNovelAgent(
            storage=self.storage,
            workflow=self.workflow,
            session_id=session_id,
        )

    def execute(self, message: str, session_id: str) -> AgentExecutionResult:
        return self.agent(session_id).handle_user_input(message)
```

全局入口：

```python
@lru_cache(maxsize=1)
def get_runtime() -> AppRuntime:
    ...
```

## 5. 分阶段实施方案

### Phase 1：运行时单例化

目标：解决“每次请求重建完整 Agent 栈”的问题。

改动：

- 新增 `runtime.py`。
- 将 `build_full_service()` 的重依赖创建移动到 `get_runtime()`。
- API 中的 `/agent/execute` 和 `/agent/execute-stream` 改为调用 `get_runtime().execute(...)`。
- 保留 CLI 现有构建方式，避免一次改动影响命令行。
- 测试中 monkeypatch `get_runtime` 或 `AppRuntime.execute`。

验收：

- 连续两次请求不会重复创建 Embedding/Chains/MemoryManager。
- `python -m compileall -f src` 通过。
- 不依赖真实 LLM/Milvus 的 API 测试可用 fake runtime 通过。

### Phase 2：SSE 事件语义稳定

目标：前端与后端之间的流式协议稳定，不再依赖一次性 JSON。

改动：

- 保留 `/agent/execute` 作为兼容接口。
- `/agent/execute-stream` 成为前端默认接口。
- 前端统一处理 `status/chunk/session/error/done`。
- 后端错误不抛 HTTP 500 中断流，而是发送 `error` + `done`。

验收：

- 前端每次提问只有一个 Agent 回复气泡。
- 回复文本逐步增长。
- 错误能显示在同一个交互流程中。
- session 状态栏正常更新。

### Phase 3：任务级互斥与取消

目标：避免同一个 `session_id` 并发触发多个章节生成，导致状态互相覆盖。

建议：

- 为每个 `session_id` 加一个轻量锁。
- 同一 session 同时只能有一个写作任务。
- 前端增加“停止生成”按钮。
- 后端维护 `run_id`，后续可取消当前任务。

验收：

- 同一 session 快速连点发送，不会并发写同一个状态文件。
- 前端能看到“当前会话已有任务运行中”的提示。

### Phase 4：LLM Token 级流式

目标：真正做到模型边生成边显示。

改动方向：

- 在 `NovelChains` 中为写作链增加 streaming 方法。
- 将 `write_chapter` 拆成可流式正文生成与最终结构化落盘两个阶段。
- 或者保留结构化 JSON 输出，但新增专门的正文流式写作链。

关键挑战：

- 当前 `PydanticOutputParser` 更适合完整 JSON，不适合 token 级 UI 增量展示。
- 章节正文流式输出与最终 `ChapterDraft` 结构化落盘需要协调。
- 记忆更新必须在完整章节生成后执行。

推荐做法：

```text
plan_retrieval -> 非流式，输出检索计划
write_chapter_stream -> 流式输出正文 markdown
store_chapter -> 保存完整正文
update_memories -> 非流式，更新长期记忆
```

验收：

- 前端能在 LLM 生成正文时实时看到增量文本。
- 生成完成后章节文件完整保存。
- 世界观和人物记忆在正文完整后更新。

## 6. 推荐文件改动清单

Phase 1 推荐改动：

```text
src/novel_agent/runtime.py       # 新增运行时单例
src/novel_agent/api.py           # 调用 runtime，不再每次 build_agent
tests/test_runtime.py            # 验证 runtime 缓存与注入
tests/test_api_stream.py         # 使用 fake runtime 验证 SSE
```

Phase 2 推荐改动：

```text
static/index.html                # 前端 SSE 事件处理完善
src/novel_agent/api.py           # SSE event helper 与错误事件
```

Phase 3 推荐改动：

```text
src/novel_agent/runtime.py       # session lock / run registry
src/novel_agent/schemas.py       # 可选 RunState / RunInfo
static/index.html                # 禁用重复发送或支持取消
```

Phase 4 推荐改动：

```text
src/novel_agent/chains.py        # streaming writing chain
src/novel_agent/service.py       # stream_write_chapter 编排
src/novel_agent/api.py           # 将 service streaming 转 SSE
```

## 7. 非目标

以下内容不应混入第一阶段：

- 不重写整个 Agent 架构。
- 不更换 Milvus。
- 不把 session 状态直接迁移数据库。
- 不一次性实现 token 级 streaming。
- 不改变现有 CLI 的使用方式。
- 不改变 `workspace/` 目录结构。

## 8. 风险与控制

### 8.1 单例缓存导致配置变更不生效

风险：修改 `novel_agent.local.toml` 后，运行中进程仍使用旧配置。

控制：

- 文档说明配置变更需重启服务。
- 后续可提供 `/admin/runtime/reload`，但不作为第一阶段目标。

### 8.2 多用户共享重依赖但状态串线

风险：共享 `NovelAgentService` 时 session 状态混淆。

控制：

- `session_id` 只传给 `PlanAndExecuteNovelAgent`。
- `AgentSessionState` 始终通过 `session_id` 读写。
- 测试覆盖不同 session 的状态隔离。

### 8.3 并发写状态文件

风险：同 session 多请求同时写 `.agent_session.<id>.json`。

控制：

- Phase 3 加 session 级锁。
- Phase 1 先不扩大并发模型。

### 8.4 SSE 中途异常

风险：HTTP 状态已经 200，后续异常无法再改成 500。

控制：

- SSE 内部统一发送 `event: error`。
- 前端收到 `error` 后展示错误，并恢复输入状态。

## 9. 验收标准

第一阶段完成后必须满足：

- `/agent/execute` 功能不退化。
- `/agent/execute-stream` 功能不退化。
- 连续请求复用同一个 runtime。
- 不需要真实 LLM/Milvus 的单元测试能通过。
- `python -m compileall -f src` 通过。
- `python -m pytest` 通过或因可选依赖明确 skip。
- 前端仍能发送消息并显示流式回复。

最终形态完成后应满足：

- 冷启动后第一次请求允许较慢，后续请求明显更快。
- 同一 session 的状态稳定延续。
- 不同 session 不串状态。
- 前端可看到任务进度、正文增量、完成状态和错误状态。
- 章节生成、保存、记忆更新顺序清晰可靠。

## 10. 推荐下一步

优先实施 Phase 1：

1. 新增 `runtime.py`，实现 `AppRuntime` 与 `get_runtime()`。
2. 修改 `api.py`，让两个 agent endpoint 调用 runtime。
3. 给 `get_runtime()` 加缓存复用测试。
4. 保持 CLI 暂时不变。

这一步性价比最高：改动小，但能直接解决“每次提问都会创建完整 Agent”的核心问题。
