import json
import os
import unittest
from contextlib import nullcontext
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from backend import server
from tools import memory


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_callback_uses_current_question_and_session(self):
        expected = [{"text": "历史问题"}]
        row = ("old", "u", "s", "历史问题", datetime(2026, 1, 1))
        with (
            patch("tools.memory.embed", side_effect=[["[0,1]"], ["[1,0]"]]) as embed,
            patch("tools.memory.store_vectors") as store,
            patch("tools.memory.recall", return_value=expected) as recall,
        ):
            result = await memory.callback_memory(
                "当前问题", user_id="u", session_id="s", question_id="q",
                history=[(*row, False)],
            )
        self.assertEqual(
            [call.args[0] for call in embed.await_args_list], [["历史问题"], ["当前问题"]]
        )
        store.assert_called_once_with([row], ["[0,1]"])
        recall.assert_called_once_with("[1,0]", "u", "s", "q", ["old"])
        self.assertEqual(result, expected)

    async def test_rag_backfills_missing_vectors_in_batches_before_recall(self):
        now = datetime(2026, 1, 1)
        pending = [(f"q{i}", "u", "s", f"历史提问 {i}", now) for i in range(33)]
        indexed = ("indexed", "u", "s", "已有向量的历史问题", now)
        history = [(*row, False) for row in pending] + [(*indexed, True)]
        stored = {indexed[0]}
        expected = [{"text": row[3]} for row in pending[:3]]

        async def embed(questions):
            return ["[1,0]" if question == "当前提问" else "[0,1]" for question in questions]

        def store(rows, vectors):
            self.assertEqual(vectors, ["[0,1]"] * len(rows))
            stored.update(row[0] for row in rows)

        def recall(vector, user_id, session_id, question_id, prior_ids):
            self.assertEqual((vector, user_id, session_id, question_id), ("[1,0]", "u", "s", "current"))
            self.assertEqual(stored, set(prior_ids))
            self.assertEqual(prior_ids, [row[0] for row in history])
            self.assertNotIn(question_id, prior_ids)
            return expected

        with (
            patch.object(memory, "embed", side_effect=embed) as encode,
            patch.object(memory, "store_vectors", side_effect=store) as write,
            patch.object(memory, "recall", side_effect=recall) as search,
        ):
            result = await memory.callback_memory(
                "当前提问", user_id="u", session_id="s",
                question_id="current", history=history,
            )

        self.assertEqual(
            [call.args[0] for call in encode.await_args_list],
            [[row[3] for row in pending[:32]], [pending[32][3]], ["当前提问"]],
        )
        self.assertEqual([call.args[0] for call in write.call_args_list], [pending[:32], pending[32:]])
        search.assert_called_once()
        self.assertEqual(result, expected)

    def test_query_filters_user_session_and_current_question_and_limits_to_three(self):
        with patch("tools.memory.postgres") as connect:
            execute = connect.return_value.__enter__.return_value.execute
            execute.return_value.fetchall.return_value = [
                (id_, f"提问{id_}", datetime(2026, 1, 1), 4) for id_ in range(3)
            ]
            result = memory.recall("[1,0]", "u", "s", "q", ["a", "b", "c", "d"])
        query, args = execute.call_args.args
        self.assertIn("WHERE user_id = %s AND session_id = %s AND question_id <> %s", query)
        self.assertIn("ORDER BY embedding <=> %s::vector", query)
        self.assertIn("LIMIT 3", query)
        self.assertEqual(args, ("u", "s", "q", ["a", "b", "c", "d"], "[1,0]"))
        self.assertEqual([row["text"] for row in result], ["提问0", "提问1", "提问2"])


class ChatTests(unittest.TestCase):
    def test_chat_runs_memory_when_requested_by_model(self):
        session_id, question_id = str(uuid4()), str(uuid4())
        model = AsyncMock()
        payloads = []
        call = {"id": "call_1", "type": "function",
                "function": {"name": "callback_memory", "arguments": "{}"}}

        def respond(url, *, json, **kwargs):
            payloads.append({**json, "messages": list(json["messages"])})
            message = (
                {"role": "assistant", "tool_calls": [call]} if len(payloads) == 1
                else {"role": "assistant", "content": "回答"}
            )
            return httpx.Response(
                200, request=httpx.Request("POST", url),
                json={"choices": [{"message": message}]},
            )

        model.post.side_effect = respond
        client = TestClient(server.app)
        history = [("old", "local", session_id, "旧问题", datetime(2026, 1, 1), True)]
        with (
            patch.dict("os.environ", {
                "LLM_API_KEY": "fake",
                "LLM_BASE_URL": "https://api.deepseek.com",
                "MEMORY_USER_ID": "local",
            }),
            patch("backend.server.save_question") as save,
            patch("backend.server.has_prior_questions", return_value=True),
            patch("backend.server.prior_questions", return_value=history),
            patch("backend.server.callback_memory", return_value=[{"text": "召回的问题"}]) as recall,
            patch("backend.server.httpx.AsyncClient", return_value=MagicMock()) as factory,
        ):
            factory.return_value.__aenter__.return_value = model
            response = client.post("/chat", json={
                "session_id": session_id,
                "question_id": question_id,
                "messages": [
                    {"role": "user", "content": "旧问题"},
                    {"role": "assistant", "content": "旧回答"},
                    {"role": "user", "content": "当前问题"},
                ],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"content": "回答", "trace": ["callback_memory: 1 matches"]})
        save.assert_called_once_with(question_id, "local", session_id, "当前问题")
        recall.assert_awaited_once_with(
            "当前问题", user_id="local", session_id=session_id,
            question_id=question_id, history=history,
        )
        self.assertEqual(len(payloads), 2)
        payload, followup = payloads
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        sent = payload["messages"]
        self.assertFalse(any(message["role"] == "tool" for message in sent))
        self.assertEqual([tool["function"]["name"] for tool in payload["tools"]], ["callback_memory"])
        result = followup["messages"][-1]
        self.assertEqual((result["role"], result["tool_call_id"]), ("tool", "call_1"))
        self.assertEqual(json.loads(result["content"]), {"matches": [{"text": "召回的问题"}]})

    def test_first_question_skips_memory_tool(self):
        upstream = AsyncMock()
        upstream.post.return_value = httpx.Response(
            200, request=httpx.Request("POST", "https://example.invalid"),
            json={"choices": [{"message": {"role": "assistant", "content": "你好"}}]},
        )
        factory = MagicMock()
        factory.__aenter__.return_value = upstream
        with (
            TestClient(server.app) as client,
            patch.dict("os.environ", {"LLM_API_KEY": "fake"}),
            patch("backend.server.save_question"),
            patch("backend.server.has_prior_questions", return_value=False),
            patch("backend.server.callback_memory") as recall,
            patch("backend.server.httpx.AsyncClient", return_value=factory),
        ):
            response = client.post("/chat", json={
                "session_id": str(uuid4()),
                "messages": [{"role": "user", "content": "第一问"}],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["trace"], ["callback_memory: skipped (no session history)"])
        recall.assert_not_called()
        upstream.post.assert_awaited_once()
        self.assertNotIn("tools", upstream.post.call_args.kwargs["json"])


@unittest.skipUnless(os.getenv("MEMORY_TEST_POSTGRES_DSN"), "Requires pgvector test database")
class PgvectorTests(unittest.TestCase):
    def test_exact_top_three_excludes_other_sessions_users_and_current_question(self):
        import psycopg

        current, session, other_session = uuid4(), uuid4(), uuid4()
        closest = [uuid4() for _ in range(4)]
        with psycopg.connect(os.environ["MEMORY_TEST_POSTGRES_DSN"]) as db:
            db.execute("""CREATE TEMP TABLE question_vectors (
                question_id uuid, user_id text, session_id uuid, question text,
                created_at timestamp DEFAULT CURRENT_TIMESTAMP, embedding vector(2)
            )""")
            rows = [
                (current, "u", session, "本轮", "[1,0]"),
                (uuid4(), "u", other_session, "旧会话", "[1,0]"),
                (uuid4(), "other", session, "别的用户", "[1,0]"),
                *((id_, "u", session, f"历史{i}", vector)
                  for i, (id_, vector) in enumerate(zip(closest, ["[4,1]", "[2,1]", "[1,1]", "[0,1]"]))),
            ]
            with db.cursor() as cur:
                cur.executemany(
                    """INSERT INTO question_vectors
                       (question_id, user_id, session_id, question, embedding)
                       VALUES (%s, %s, %s, %s, %s::vector)""", rows
                )
            with patch("tools.memory.postgres", return_value=nullcontext(db)):
                result = memory.recall("[1,0]", "u", str(session), str(current), list(map(str, closest)))
        self.assertEqual([row["question_id"] for row in result], list(map(str, closest[:3])))
