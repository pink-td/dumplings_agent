"""基于 Textual 的终端聊天界面，负责收集输入并显示后端回复。"""

import os  # 读取后端服务地址等环境变量。
from uuid import uuid4  # 为会话和提交生成独立标识。

import httpx  # 通过异步 HTTP 请求调用后端。
from dotenv import load_dotenv  # 从 .env 文件加载本地配置。
from textual import work  # 让 Textual 在后台运行异步任务。
from textual.app import App, ComposeResult  # 提供 TUI 应用基类和组件组合类型。
from textual.widgets import Footer, Input, RichLog  # 导入输入框、日志区和快捷键提示栏。

load_dotenv()  # 加载当前目录下的 .env 配置。


class Assistant(App):  # 定义终端聊天应用。
    CSS = "Input { dock: bottom; } RichLog { height: 1fr; }"  # 输入框固定在底部，日志占据剩余空间。
    BINDINGS = [("ctrl+c", "quit", "退出"), ("ctrl+l", "clear", "新对话")]  # 注册退出和清空对话快捷键。

    def compose(self) -> ComposeResult:  # 创建并返回界面中的控件。
        yield RichLog(wrap=True, markup=False)  # 创建自动换行且不解析标记的聊天记录区。
        yield Input(placeholder="输入消息，Enter 发送")  # 创建接收用户消息的输入框。
        yield Footer()  # 显示快捷键提示。

    def on_mount(self):  # 界面挂载完成时初始化会话状态。
        self.messages = []  # 在内存中保存当前对话的消息历史。
        self.session_id = str(uuid4())  # 启动时创建新会话。
        self.query_one(Input).focus()  # 将键盘焦点放到输入框。

    def action_clear(self):  # 响应 Ctrl+L，清空当前对话。
        if not self.query_one(Input).disabled:  # 仅在没有请求处理中执行清空。
            self.messages.clear()  # 清除内存中的对话历史。
            self.session_id = str(uuid4())  # 切换记忆检索范围。
            self.query_one(RichLog).clear()  # 清除屏幕上的聊天记录。

    @work  # 将异步提交处理作为 Textual 后台工作运行。
    async def on_input_submitted(self, event: Input.Submitted):  # 处理用户按 Enter 提交的消息。
        if not event.value.strip():  # 忽略空白消息。
            return  # 不向后端发送空内容。
        box = self.query_one(Input)  # 获取消息输入框。
        log = self.query_one(RichLog)  # 获取聊天记录显示区。
        box.value = ""  # 清空输入框，准备下一条消息。
        box.disabled = True  # 请求期间禁用输入，避免并发提交。
        log.write(f"你：{event.value}\n思考中…")  # 显示用户消息和等待提示。
        pending = self.messages + [{"role": "user", "content": event.value}]  # 将新消息附加到待发送历史副本。
        try:  # 捕获 HTTP、响应解析和字段读取错误。
            async with httpx.AsyncClient(timeout=750) as client:  # 创建超时为 750 秒的异步 HTTP 客户端。
                response = await client.post(os.getenv("AGENT_URL", "http://127.0.0.1:8000") + "/chat",  # 向配置的 Agent 服务发送聊天请求。
                                             json={  # 发送本次提交和会话标识。
                                                 "messages": pending,  # 传递对话历史。
                                                 "session_id": self.session_id,  # 限定记忆范围。
                                                 "question_id": str(uuid4()),  # 标识本轮提问。
                                             })  # 结束请求参数。
                response.raise_for_status()  # 对非成功 HTTP 状态码抛出异常。
                data = response.json()  # 将响应正文解析为 JSON 对象。
            for step in data["trace"]:  # 逐条处理后端返回的工具执行记录。
                log.write(f"工具：{step}")  # 在聊天记录中显示工具及其结果。
            log.write(f"助手：{data['content']}\n")  # 显示助手的最终回复。
            self.messages = pending + [{"role": "assistant", "content": data["content"]}]  # 成功后保存本轮用户和助手消息。
        except httpx.HTTPStatusError as error:  # 优先显示后端返回的具体错误。
            detail = None  # 默认保留 HTTP 状态信息。
            try:  # 后端也可能返回非 JSON 错误页面。
                payload = error.response.json()  # 读取 FastAPI 错误响应。
                if isinstance(payload, dict):  # 只从 JSON 对象中读取错误详情。
                    detail = payload.get("detail")  # 取后端提供的错误原因。
            except ValueError:  # 非 JSON 响应退回到 HTTP 错误。
                pass  # 保留默认错误信息。
            log.write(f"请求失败：{detail or error}")  # 在界面显示错误详情。
        except (httpx.HTTPError, ValueError, KeyError) as error:  # 捕获网络错误、无效 JSON 或缺少响应字段。
            log.write(f"请求失败：{error}")  # 在界面显示失败原因。
        finally:  # 无论请求成功与否都恢复输入状态。
            box.disabled = False  # 重新启用输入框。
            box.focus()  # 将焦点放回输入框，便于继续对话。


if __name__ == "__main__":  # 仅在直接运行此文件时启动应用。
    Assistant().run()  # 创建并运行终端聊天应用。
