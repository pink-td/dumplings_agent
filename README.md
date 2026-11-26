# Dumplings Agent

## 项目结构

GitHub Actions 在推送、拉取请求或手动触发时运行测试。CI 使用 Python 3.12 和独立的 PostgreSQL 17 + pgvector 服务，先执行建表脚本，再运行单元测试、真实向量检索测试，以及从 TUI 通过 HTTP 到后端和数据库的对话流程测试。对话流程使用模拟聊天模型和固定嵌入向量，无需配置 API Key，也不下载嵌入模型。

| 目录 | 职责 |
| --- | --- |
| `frontend/` | Textual 终端界面和会话切换 |
| `backend/` | FastAPI 聊天接口和模型调用流程 |
| `tools/` | 会话记忆工具和数据库建表脚本 |
| `tests/` | 聊天接口和记忆检索测试 |

以下命令均从项目根目录运行。

## 会话记忆

1. 在装有 pgvector 的 PostgreSQL 数据库执行 `tools/memory-postgres.sql`。同一个库中，`user_questions` 保存原始提问，`question_vectors` 保存向量。
2. 按 `.env.example` 设置 `MEMORY_POSTGRES_DSN`。项目用 sentence-transformers 在本机运行 Qwen3-Embedding-0.6B，生成 1024 维向量。首次加载会下载模型；也可以将 `EMBEDDING_MODEL_PATH` 指向已下载的模型目录。无需启动 Ollama 或配置嵌入 API Key。
3. 用 `uv sync` 安装依赖。
4. 正常启动后端和 TUI。后端每轮保存当前用户提问。有同会话历史时，模型可以按需调用 `callback_memory`，召回最多三条历史用户提问。按 Ctrl+L 创建的新会话有独立的 ID。直接调用 `/chat` 时须提供 UUID 格式的 `session_id`，重试同一提交时复用 `question_id`。

重复执行建表脚本可迁移旧库。原 1536 维向量保存在 `question_vectors_1536_archive`，原始问题保留并标记待索引。

模型调用 `callback_memory` 时，后端从 `user_questions` 读取本轮之前的同会话提问，每批最多 32 条补齐缺失的向量，确认向量表覆盖全部候选后才召回。向量写入和同步标记在同一事务提交。补齐失败或向量缺失时，本轮请求返回 503。本服务按本机单用户运行。

从项目根目录运行 `uv run python -m unittest -v tests.test_memory`。单元测试用固定向量和模拟服务验证工具调用、历史向量分批补齐及结果回传，不会调用 DeepSeek 或下载模型。如果设置 `MEMORY_TEST_POSTGRES_DSN` 指向已启用 pgvector 的测试库，还会使用临时表验证真实的相似度排序、前三条和会话隔离。

最小 FastAPI + Textual 命令行助手，无 LangChain。使用支持 Chat Completions 和 tool calling 的 OpenAI 兼容接口。

```powershell
uv sync
Copy-Item .env.example .env
# 编辑 .env，填写 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL
uv run uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

在根目录的 `config.toml` 中选择模型入口，保存后重启项目后端。

- `active_provider = "third_party"` 使用原有 API。已有的 `.env` 地址、模型名和密钥继续生效。
- `active_provider = "llamacpp"` 使用本机的 `llama-server`。先启动模型服务，默认地址是 `http://127.0.0.1:8080/v1`，模型别名是 `qwen3.5-4b-gguf`。如果启动参数不同，修改同一配置文件里的 `[providers.llamacpp]`。

另开终端，在项目目录运行：

```powershell
uv run python -m frontend.tui
```

Enter 发送，Ctrl+L 新对话，Ctrl+C 退出。例如：“列出当前目录，然后读取 README.md 并总结”。

后端最多请求模型 8 次。模型请求 `callback_memory` 时，后端才执行召回，并将结果作为工具消息交回模型。TUI 在回答完成后显示召回条数或跳过原因。

对话历史保存在 TUI 内存，退出即清空；不包含流式输出、文件修改、Shell 执行和持久化。后端仅供本机使用，未提供认证。真实 API 调用需要自行配置密钥。
