import asyncio
import json
import os
import socket
import unittest
from contextlib import nullcontext
from unittest.mock import patch
from uuid import uuid4

import psycopg
import uvicorn
from fastapi import FastAPI

from backend import server
from frontend.tui import Assistant, Input, RichLog
from tools import memory


@unittest.skipUnless(os.getenv("MEMORY_TEST_POSTGRES_DSN"), "Requires pgvector test database")
class ChatFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_tui_chat_retrieves_history_through_http_and_pgvector(self):
        first_question = "周六在北门集合，时间是早上五点四十。"
        followup = "我们约在哪里、几点集合？"
        expected_reply = "北门，早上五点四十。"
        user_id = f"ci-{uuid4()}"
        upstream_calls = []
        app = FastAPI()

        @app.post("/model/chat/completions")
        async def fake_model(payload: dict):
            upstream_calls.append(payload)
            messages = payload["messages"]
            if messages[-1]["role"] == "tool":
                matches = json.loads(messages[-1]["content"])["matches"]
                self.assertEqual([match["text"] for match in matches], [first_question])
                self.assertEqual(messages[-1]["tool_call_id"], "recall_1")
                message = {"role": "assistant", "content": expected_reply}
            elif messages[-1]["content"] == followup:
                self.assertEqual(payload["tools"], [memory.MEMORY_TOOL])
                message = {"role": "assistant", "tool_calls": [{
                    "id": "recall_1",
                    "type": "function",
                    "function": {"name": "callback_memory", "arguments": "{}"},
                }]}
            else:
                self.assertNotIn("tools", payload)
                message = {"role": "assistant", "content": "记下了。"}
            return {"choices": [{"message": message}]}

        app.mount("/", server.app)
        with (
            psycopg.connect(os.environ["MEMORY_TEST_POSTGRES_DSN"]) as db,
            socket.socket() as listener,
        ):
            # Each connection sees its own temporary tables; no app records are changed.
            for table in ("user_questions", "question_vectors"):
                db.execute(f"CREATE TEMP TABLE {table} (LIKE public.{table} INCLUDING ALL)")
            listener.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{listener.getsockname()[1]}"
            runner = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
            task = asyncio.create_task(runner.serve(sockets=[listener]))
            try:
                async with asyncio.timeout(10):
                    while not runner.started:
                        if task.done():
                            await task
                            self.fail("Test HTTP server stopped before startup")
                        await asyncio.sleep(0.01)
                vector = "[1," + ",".join(["0"] * 1023) + "]"
                with (
                    patch.dict(os.environ, {
                        "AGENT_URL": url,
                        "LLM_BASE_URL": url + "/model",
                        "LLM_API_KEY": "test-only",
                        "MEMORY_USER_ID": user_id,
                    }),
                    patch.object(memory, "postgres", return_value=nullcontext(db)),
                    patch.object(memory, "embed", side_effect=[[vector], [vector]]) as embed,
                ):
                    tui = Assistant()
                    async with tui.run_test(size=(120, 30)) as pilot:
                        for question in (first_question, followup):
                            tui.query_one(Input).value = question
                            await pilot.press("enter")
                            await asyncio.wait_for(tui.workers.wait_for_complete(), timeout=10)
                        log = "\n".join(line.text for line in tui.query_one(RichLog).lines)
                    self.assertEqual(tui.messages[-1]["content"], expected_reply)
                    self.assertIn("callback_memory: 1 matches", log)
                    self.assertEqual([call.args[0] for call in embed.await_args_list],
                                     [[first_question], [followup]])
                self.assertEqual(len(upstream_calls), 3)
                self.assertEqual(
                    db.execute(
                        "SELECT question, indexed FROM user_questions WHERE user_id = %s "
                        "AND session_id = %s ORDER BY created_at, question_id",
                        (user_id, tui.session_id),
                    ).fetchall(),
                    [(first_question, True), (followup, False)],
                )
                self.assertEqual(
                    db.execute("SELECT question, vector_dims(embedding) FROM question_vectors").fetchall(),
                    [(first_question, 1024)],
                )
            finally:
                runner.should_exit = True
                await asyncio.wait_for(task, timeout=10)
