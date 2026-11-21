BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS user_questions (
    question_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    session_id UUID NOT NULL,
    question TEXT NOT NULL,
    created_at TIMESTAMP(6) NOT NULL DEFAULT (clock_timestamp() AT TIME ZONE 'UTC'),
    indexed BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS user_questions_scope
    ON user_questions (user_id, session_id, created_at, question_id);
CREATE INDEX IF NOT EXISTS user_questions_pending
    ON user_questions (created_at, question_id) WHERE NOT indexed;

-- Keep the previous vectors for inspection and rebuild from the source texts.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_attribute
        WHERE attrelid = to_regclass('public.question_vectors')
          AND attname = 'embedding'
          AND NOT attisdropped
          AND format_type(atttypid, atttypmod) = 'vector(1536)'
    ) THEN
        ALTER TABLE public.question_vectors RENAME TO question_vectors_1536_archive;
        UPDATE public.user_questions SET indexed = FALSE WHERE indexed;
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS question_vectors (
    question_id UUID CONSTRAINT question_vectors_qwen3_pkey PRIMARY KEY,
    user_id TEXT NOT NULL,
    session_id UUID NOT NULL,
    question TEXT NOT NULL,
    created_at TIMESTAMP(6) NOT NULL,
    embedding VECTOR(1024) NOT NULL
);
CREATE INDEX IF NOT EXISTS question_vectors_qwen3_scope
    ON question_vectors (user_id, session_id);
COMMIT;
