# Dumplings Agent 架构评审

当前架构适合本地单用户 Agent。单模型、单工具和有明确上限的 ReAct 式循环足以支撑现在的需求。下一步优先修复长会话和重试行为，再把模型与工具循环从 HTTP 接口中拆出来。[OpenAI Agent 工程指南](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/) · [Anthropic Agent 工程实践](https://www.anthropic.com/engineering/building-effective-agents)

## 1. 目录组织和模块边界

| 位置 | 建议 |
| --- | --- |
| [frontend/tui.py](frontend/tui.py) | 保留界面、会话 ID 和 HTTP 提交逻辑。当前只有一个客户端，可以继续在同一文件维护这些行为。 |
| [backend/server.py](backend/server.py) | 把模型请求和工具循环提取到 `backend/agent.py`。接口保留请求校验、会话范围和 HTTP 错误映射。提取后可以独立测试工具调用与结果回传。 |
| [tools/memory.py](tools/memory.py) | 保留工具定义、索引和检索逻辑。让 `callback_memory()` 自己读取候选历史，调用方只传用户、会话、提问 ID 和当前问题原文。 |
| [tools/memory-postgres.sql](tools/memory-postgres.sql) | 等出现第二次实际结构迁移，再把建表和迁移脚本拆到 `db/migrations/` 并按顺序管理。 |

## 2. 架构优化

1. **给模型上下文设上限。** TUI 目前发送完整对话，而后端最多接收 100 条消息。完成 50 轮后，第 51 次提问会带上 101 条消息并被拒绝。建议 TUI 只发送最近若干轮，数据库保留历史用户提问，模型在上下文不足时按需调用记忆工具。当前只保存用户提问，因此工具无法可靠还原助手以前的回答。
2. **重试复用同一个 `question_id`。** 当前每次提交都会生成新 ID。如果原文已经入库但模型超时，用户重试可能产生重复记录。把 ID 绑定到一次提交，重试沿用该 ID，新的提交才生成新 ID。
3. **衡量召回质量和延迟。** 保留两个自然对话回归场景：历史仍在上下文中，模型可以直接回答；历史已移出上下文，模型应主动查找。补充「有历史但没有相关答案」的场景。记录命中的提问 ID、距离、补齐数量和耗时，再决定是否设置相关度门槛。
4. **多人使用时验证会话归属。** 当前 `MEMORY_USER_ID` 适合本地单用户和测试隔离。对外提供服务时，从已验证的身份获取用户 ID，并在读取会话和执行召回前校验归属。

## 3. 技术选型

| 选型 | 判断 |
| --- | --- |
| Textual + FastAPI | 适合本地终端应用。HTTP 接口便于独立测试后端，也能供其他客户端复用。 |
| DeepSeek + HTTPX + 手写工具循环 | 一个工具时足够。把供应商参数和消息兼容处理集中到 `agent.py`，等确实需要多供应商、流式工具调用或暂停恢复时再考虑框架。 |
| PostgreSQL + pgvector | 保留现有按会话过滤后的精确搜索。先看数据量和耗时，再评估 HNSW。近似索引会在速度和召回之间做取舍，结合会话过滤时应以实测为准。[pgvector 的索引与过滤说明](https://github.com/pgvector/pgvector#filtering) |
| Qwen3 Embedding 0.6B + sentence-transformers | 适合本地嵌入，不需要云端嵌入 API。当前加锁串行编码，单用户可以接受。若延迟上升，先分别测首次加载、历史补齐和查询耗时，再考虑拆成独立推理服务。 |

## 实施顺序

1. 限制上下文长度，并让重试复用提问 ID。
2. 提取 `backend/agent.py`，收紧记忆工具的调用参数。
3. 补充自然对话的召回回归用例和耗时日志。
