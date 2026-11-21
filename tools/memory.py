"""Store user questions in PostgreSQL and retrieve indexed questions from pgvector."""

import asyncio
import json
import os
from functools import lru_cache
from threading import Lock

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_DIMENSIONS = 1024
MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "callback_memory",
        "description": "Recall up to three relevant earlier user questions in this session.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}
_embedding_lock = Lock()


def postgres():
    import psycopg

    return psycopg.connect(os.environ["MEMORY_POSTGRES_DSN"])


def save_question(question_id, user_id, session_id, question):
    with postgres() as db, db.cursor() as cur:
        cur.execute(
            """INSERT INTO user_questions (question_id, user_id, session_id, question)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (question_id) DO NOTHING""",
            (question_id, user_id, session_id, question),
        )
        cur.execute(
            "SELECT user_id, session_id::text, question FROM user_questions WHERE question_id = %s",
            (question_id,),
        )
        if cur.fetchone() != (user_id, session_id, question):
            raise ValueError("Question ID already belongs to a different submission")


@lru_cache(maxsize=1)
def _embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        os.getenv("EMBEDDING_MODEL_PATH") or EMBEDDING_MODEL,
        tokenizer_kwargs={"padding_side": "left"},
    )


def _encode(questions):
    with _embedding_lock:
        vectors = _embedding_model().encode(
            questions, normalize_embeddings=True, show_progress_bar=False
        ).tolist()
    if len(vectors) != len(questions) or any(
        len(vector) != EMBEDDING_DIMENSIONS for vector in vectors
    ):
        raise ValueError("Expected one 1024-dimensional vector per question")
    return [json.dumps(vector, allow_nan=False) for vector in vectors]


async def embed(questions):
    return await asyncio.to_thread(_encode, questions)


_PRIOR_SCOPE = """
    FROM user_questions AS q
    JOIN user_questions AS current_q ON current_q.question_id = %s
    WHERE q.user_id = %s AND q.session_id = %s
      AND (q.created_at, q.question_id) < (current_q.created_at, current_q.question_id)
"""


def has_prior_questions(user_id, session_id, question_id):
    with postgres() as db:
        return db.execute(
            "SELECT EXISTS (SELECT 1 " + _PRIOR_SCOPE + ")",
            (question_id, user_id, session_id),
        ).fetchone()[0]


def prior_questions(user_id, session_id, question_id):
    with postgres() as db, db.cursor() as cur:
        cur.execute(
            """SELECT q.question_id, q.user_id, q.session_id, q.question,
                      q.created_at, q.indexed """ + _PRIOR_SCOPE,
            (question_id, user_id, session_id),
        )
        return cur.fetchall()


def recall(vector, user_id, session_id, question_id, prior_ids):
    with postgres() as db:
        rows = db.execute(
            """SELECT question_id, question, created_at, count(*) OVER ()
               FROM question_vectors
               WHERE user_id = %s AND session_id = %s AND question_id <> %s
                 AND question_id = ANY(%s::uuid[])
               ORDER BY embedding <=> %s::vector, created_at DESC, question_id
               LIMIT 3""",
            (user_id, session_id, question_id, prior_ids, vector),
        ).fetchall()
    if not rows or rows[0][3] != len(prior_ids):
        raise ValueError("Session history is missing vectors")
    return [
        {"question_id": str(id_), "text": question, "created_at": created.isoformat()}
        for id_, question, created, _ in rows
    ]


async def callback_memory(question, *, user_id, session_id, question_id, history):
    """Use the exact current question and backend supplied scope."""
    if not history:
        return []
    pending = [row[:5] for row in history if not row[5]]
    for start in range(0, len(pending), 32):
        batch = pending[start:start + 32]
        vectors = await embed([row[3] for row in batch])
        await asyncio.to_thread(store_vectors, batch, vectors)
    (vector,) = await embed([question])
    return await asyncio.to_thread(
        recall, vector, user_id, session_id, question_id, [row[0] for row in history]
    )


def store_vectors(rows, vectors):
    with postgres() as db, db.cursor() as cur:
        cur.executemany(
            """INSERT INTO question_vectors
                   (question_id, user_id, session_id, question, created_at, embedding)
               VALUES (%s, %s, %s, %s, %s, %s::vector)
               ON CONFLICT (question_id) DO UPDATE SET embedding = EXCLUDED.embedding""",
            [(*row, vector) for row, vector in zip(rows, vectors, strict=True)],
        )
        cur.executemany(
            "UPDATE user_questions SET indexed = TRUE WHERE question_id = %s",
            [(row[0],) for row in rows],
        )


