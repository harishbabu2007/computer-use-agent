-- Initial schema for the local computer-use agent.
-- Conventions: ISO-8601 UTC timestamps in TEXT, JSON payloads in TEXT columns,
-- every row that belongs to a conversation is scoped by session_id.

CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'archived')),
    summary         TEXT,
    summary_updated_at TEXT,
    token_estimate  INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_status_updated
    ON sessions (status, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    message_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    task_id         TEXT,
    role            TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
    content         TEXT NOT NULL,
    parts_json      TEXT,
    token_estimate  INTEGER NOT NULL DEFAULT 0,
    is_summarized   INTEGER NOT NULL DEFAULT 0 CHECK (is_summarized IN (0, 1)),
    metadata_json   TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session
    ON messages (session_id, message_id);
CREATE INDEX IF NOT EXISTS idx_messages_unsummarized
    ON messages (session_id, is_summarized, message_id);

CREATE TABLE IF NOT EXISTS tool_executions (
    execution_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    task_id         TEXT NOT NULL,
    message_id      INTEGER REFERENCES messages(message_id) ON DELETE SET NULL,
    tool_call_id    TEXT NOT NULL,
    tool_name       TEXT NOT NULL,
    arguments_json  TEXT NOT NULL,
    result_json     TEXT,
    status          TEXT NOT NULL CHECK (status IN ('ok', 'error', 'timeout', 'denied', 'skipped')),
    error_kind      TEXT,
    risk            TEXT,
    duration_ms     INTEGER,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tool_session
    ON tool_executions (session_id, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_tool_call_once
    ON tool_executions (session_id, task_id, tool_call_id);

CREATE TABLE IF NOT EXISTS tasks (
    task_id         TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    objective       TEXT NOT NULL,
    status          TEXT NOT NULL,
    plan_json       TEXT,
    state_json      TEXT,
    iterations      INTEGER NOT NULL DEFAULT 0,
    actions         INTEGER NOT NULL DEFAULT 0,
    model_calls     INTEGER NOT NULL DEFAULT 0,
    recoveries      INTEGER NOT NULL DEFAULT 0,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    result_summary  TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_session
    ON tasks (session_id, started_at DESC);

CREATE TABLE IF NOT EXISTS session_summaries (
    summary_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    level           INTEGER NOT NULL DEFAULT 1 CHECK (level BETWEEN 1 AND 2),
    content         TEXT NOT NULL,
    covers_from     INTEGER,
    covers_to       INTEGER,
    token_estimate  INTEGER,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_summaries_session
    ON session_summaries (session_id, level, summary_id);

CREATE TABLE IF NOT EXISTS attachments (
    attachment_id   TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    kind            TEXT NOT NULL,
    path            TEXT NOT NULL,
    sha256          TEXT,
    bytes           INTEGER,
    width           INTEGER,
    height          INTEGER,
    created_at      TEXT NOT NULL,
    expires_at      TEXT
);
CREATE INDEX IF NOT EXISTS idx_attachments_session
    ON attachments (session_id, created_at DESC);

CREATE TABLE IF NOT EXISTS model_calls (
    call_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT,
    task_id         TEXT,
    task_type       TEXT NOT NULL,
    provider        TEXT NOT NULL,
    model           TEXT,
    routed_via      TEXT,
    prompt_tokens   INTEGER,
    completion_tokens INTEGER,
    latency_ms      INTEGER,
    status          TEXT NOT NULL,
    error_kind      TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_model_calls_session
    ON model_calls (session_id, created_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    content='messages',
    content_rowid='message_id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS messages_fts_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts (rowid, content) VALUES (new.message_id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts (messages_fts, rowid, content)
    VALUES ('delete', old.message_id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts (messages_fts, rowid, content)
    VALUES ('delete', old.message_id, old.content);
    INSERT INTO messages_fts (rowid, content) VALUES (new.message_id, new.content);
END;

CREATE TABLE IF NOT EXISTS app_state (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL
);
