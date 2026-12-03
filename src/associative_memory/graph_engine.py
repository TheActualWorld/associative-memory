"""Hybrid Vector-Graph Associative Memory Engine (SQLite + FTS5 + Spreading Activation)."""

import json
import math
import os
import re
import socket
import sqlite3
import struct
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    AGENT_NAME,
    ANTIGRAVITY_BRAIN_DIRS,
    CLAUDE_PROJECTS_DIR,
    DAEMON_SOCK,
    DB_PATH,
    EMBED_DIM,
    EMBED_MODEL,
    MEMORY_HOME,
    USER_NAME,
    now_dt,
    now_str,
    today_str,
)

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    category TEXT NOT NULL,
    summary TEXT NOT NULL,
    emotional_valence REAL DEFAULT 0.0,
    salience REAL DEFAULT 5.0,
    access_count INTEGER DEFAULT 1,
    last_accessed TIMESTAMP DEFAULT (datetime('now', 'localtime')),
    created_at TIMESTAMP DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    target_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    relation TEXT NOT NULL,
    weight REAL DEFAULT 0.8,
    context TEXT,
    UNIQUE(source_id, target_id, relation)
);

CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    emotion TEXT,
    salience REAL DEFAULT 6.0,
    created_at TIMESTAMP DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS episode_nodes (
    episode_id INTEGER REFERENCES episodes(id) ON DELETE CASCADE,
    node_id INTEGER REFERENCES nodes(id) ON DELETE CASCADE,
    PRIMARY KEY (episode_id, node_id)
);

CREATE TABLE IF NOT EXISTS episodic_buffer (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    step_index INTEGER,
    timestamp TIMESTAMP DEFAULT (datetime('now', 'localtime')),
    event_type TEXT NOT NULL DEFAULT 'dialogue',
    actor TEXT NOT NULL,
    target TEXT,
    content TEXT NOT NULL,
    emotional_valence REAL DEFAULT 0.0,
    salience REAL DEFAULT 5.0,
    context TEXT,
    consolidated INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_episodic_buffer_consolidated ON episodic_buffer(consolidated, timestamp);
CREATE INDEX IF NOT EXISTS idx_episodic_buffer_session ON episodic_buffer(session_id, step_index);

CREATE VIRTUAL TABLE IF NOT EXISTS episodic_buffer_fts USING fts5(
    content,
    actor UNINDEXED,
    session_id UNINDEXED,
    event_type UNINDEXED,
    content='episodic_buffer',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS episodic_buffer_ai AFTER INSERT ON episodic_buffer BEGIN
    INSERT INTO episodic_buffer_fts(rowid, content, actor, session_id, event_type)
    VALUES (new.id, new.content, new.actor, new.session_id, new.event_type);
END;

CREATE TRIGGER IF NOT EXISTS episodic_buffer_ad AFTER DELETE ON episodic_buffer BEGIN
    INSERT INTO episodic_buffer_fts(episodic_buffer_fts, rowid, content, actor, session_id, event_type)
    VALUES ('delete', old.id, old.content, old.actor, old.session_id, old.event_type);
END;

CREATE TRIGGER IF NOT EXISTS episodic_buffer_au AFTER UPDATE ON episodic_buffer BEGIN
    INSERT INTO episodic_buffer_fts(episodic_buffer_fts, rowid, content, actor, session_id, event_type)
    VALUES ('delete', old.id, old.content, old.actor, old.session_id, old.event_type);
    INSERT INTO episodic_buffer_fts(rowid, content, actor, session_id, event_type)
    VALUES (new.id, new.content, new.actor, new.session_id, new.event_type);
END;

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT UNIQUE NOT NULL,
    start_time TIMESTAMP NOT NULL,
    end_time TIMESTAMP NOT NULL,
    turns INTEGER DEFAULT 0,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    key_actions TEXT,
    topics TEXT,
    is_current INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_type TEXT NOT NULL,
    target_id INTEGER NOT NULL,
    model TEXT NOT NULL DEFAULT 'gemini-embedding-001',
    dim INTEGER NOT NULL DEFAULT 768,
    vector BLOB NOT NULL,
    created_at TIMESTAMP DEFAULT (datetime('now', 'localtime')),
    UNIQUE(target_type, target_id, model)
);

CREATE INDEX IF NOT EXISTS idx_embeddings_lookup ON embeddings(target_type, target_id, model);

CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    name, summary, category,
    content='nodes',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS nodes_ai AFTER INSERT ON nodes BEGIN
  INSERT INTO nodes_fts(rowid, name, summary, category) VALUES (new.id, new.name, new.summary, new.category);
END;

CREATE TRIGGER IF NOT EXISTS nodes_ad AFTER DELETE ON nodes BEGIN
  INSERT INTO nodes_fts(nodes_fts, rowid, name, summary, category) VALUES('delete', old.id, old.name, old.summary, old.category);
END;

CREATE TRIGGER IF NOT EXISTS nodes_au AFTER UPDATE ON nodes BEGIN
  INSERT INTO nodes_fts(nodes_fts, rowid, name, summary, category) VALUES('delete', old.id, old.name, old.summary, old.category);
  INSERT INTO nodes_fts(rowid, name, summary, category) VALUES (new.id, new.name, new.summary, new.category);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts USING fts5(
    title, summary, key_actions, topics,
    content='sessions',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS sessions_ai AFTER INSERT ON sessions BEGIN
  INSERT INTO sessions_fts(rowid, title, summary, key_actions, topics) VALUES (new.id, new.title, new.summary, new.key_actions, new.topics);
END;

CREATE TRIGGER IF NOT EXISTS sessions_ad AFTER DELETE ON sessions BEGIN
  INSERT INTO sessions_fts(sessions_fts, rowid, title, summary, key_actions, topics) VALUES('delete', old.id, old.title, old.summary, old.key_actions, old.topics);
END;

CREATE TRIGGER IF NOT EXISTS sessions_au AFTER UPDATE ON sessions BEGIN
  INSERT INTO sessions_fts(sessions_fts, rowid, title, summary, key_actions, topics) VALUES('delete', old.id, old.title, old.summary, old.key_actions, old.topics);
  INSERT INTO sessions_fts(rowid, title, summary, key_actions, topics) VALUES (new.id, new.title, new.summary, new.key_actions, new.topics);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    title, content,
    content='episodes',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
  INSERT INTO episodes_fts(rowid, title, content) VALUES (new.id, new.title, new.content);
END;

CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
  INSERT INTO episodes_fts(episodes_fts, rowid, title, content) VALUES('delete', old.id, old.title, old.content);
END;

CREATE TRIGGER IF NOT EXISTS episodes_au AFTER UPDATE ON episodes BEGIN
  INSERT INTO episodes_fts(episodes_fts, rowid, title, content) VALUES('delete', old.id, old.title, old.content);
  INSERT INTO episodes_fts(rowid, title, content) VALUES (new.id, new.title, new.content);
END;

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    step_index INTEGER,
    timestamp TIMESTAMP,
    sender TEXT NOT NULL,
    content TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
CREATE INDEX IF NOT EXISTS idx_messages_sender ON messages(sender);
CREATE INDEX IF NOT EXISTS idx_messages_session_step ON messages(session_id, step_index);
CREATE INDEX IF NOT EXISTS idx_messages_timestamp ON messages(timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_sender_ts ON messages(sender, timestamp DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    sender UNINDEXED,
    session_id UNINDEXED,
    timestamp UNINDEXED,
    content='messages',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts(rowid, content, sender, session_id, timestamp)
  VALUES (new.id, new.content, new.sender, new.session_id, new.timestamp);
END;

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content, sender, session_id, timestamp)
  VALUES ('delete', old.id, old.content, old.sender, old.session_id, old.timestamp);
END;
"""


def get_conn(db_path: Path = DB_PATH, readonly: bool = False) -> sqlite3.Connection:
    db_path = Path(db_path)
    if readonly and db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA query_only = ON;")
        return conn
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.executescript(SCHEMA)
    return conn


def pack_vector(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    return struct.pack(f"<{len(arr)}f", *arr.tolist())


def unpack_vector(blob: bytes) -> np.ndarray:
    count = len(blob) // 4
    return np.asarray(struct.unpack(f"<{count}f", blob), dtype=np.float32)


def compute_salience(text: str, role: str = "user") -> Tuple[float, float]:
    """Compute (salience [1..10], emotional_valence [-1..1]) for a message or event."""
    if not text:
        return 3.0, 0.0
    lower = text.lower()
    salience = 4.5
    valence = 0.0

    high_signal_kw = [
        "error", "failed", "broken", "bug", "fix", "deploy", "architecture",
        "decision", "config", "database", "schema", "secret", "token", "key",
        "server", "vps", "ssh", "docker", "systemd", "hook", "daemon", "always",
        "never", "remember", "important", "critical", "crash", "oom", "panic",
    ]
    hits = sum(1 for kw in high_signal_kw if kw in lower)
    salience += min(3.5, hits * 0.7)

    if len(text) > 300:
        salience += 0.8
    elif len(text) < 20:
        salience -= 1.0

    pos_kw = ["worked", "fixed", "clean", "nice", "awesome", "shipped", "solved", "passed"]
    neg_kw = ["broken", "failed", "crash", "error", "fuck", "trash", "stuck", "timeout"]
    pos = sum(1 for kw in pos_kw if kw in lower)
    neg = sum(1 for kw in neg_kw if kw in lower)
    if pos or neg:
        valence = max(-1.0, min(1.0, (pos - neg) * 0.35))
        salience += min(1.0, (pos + neg) * 0.3)

    if role in ("system", "decision"):
        salience += 0.5

    return round(max(1.0, min(10.0, salience)), 2), round(valence, 2)


def sanitize_fts_query(query: str) -> str:
    """Build a safe FTS5 OR query from free-form text."""
    tokens = re.findall(r"[A-Za-z0-9_\u0600-\u06FF]+", query or "")
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
        "for", "of", "and", "or", "with", "that", "this", "it", "you", "me",
        "my", "we", "i", "do", "did", "what", "how", "why", "when", "where",
    }
    filtered = [t for t in tokens if len(t) >= 2 and t.lower() not in stopwords]
    if not filtered:
        filtered = [t for t in tokens if len(t) >= 2]
    if not filtered:
        return ""
    return " OR ".join(f'"{t}"' for t in filtered[:12])


def upsert_node(
    conn: sqlite3.Connection,
    name: str,
    category: str,
    summary: str,
    salience: float = 5.0,
    emotional_valence: float = 0.0,
) -> int:
    now = now_str()
    existing = conn.execute(
        "SELECT id, summary, salience, access_count FROM nodes WHERE LOWER(name) = LOWER(?)",
        (name,),
    ).fetchone()
    if existing:
        new_salience = max(float(existing["salience"]), float(salience))
        new_summary = summary if len(summary) > len(existing["summary"]) else existing["summary"]
        conn.execute(
            """UPDATE nodes
               SET summary = ?, category = ?, salience = ?, emotional_valence = ?,
                   access_count = access_count + 1, last_accessed = ?
               WHERE id = ?""",
            (new_summary, category, new_salience, emotional_valence, now, existing["id"]),
        )
        return int(existing["id"])
    cur = conn.execute(
        """INSERT INTO nodes (name, category, summary, emotional_valence, salience, last_accessed, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (name, category, summary, emotional_valence, salience, now, now),
    )
    return int(cur.lastrowid)


def add_edge(
    conn: sqlite3.Connection,
    source_id: int,
    target_id: int,
    relation: str,
    weight: float = 0.8,
    context: Optional[str] = None,
) -> None:
    if source_id == target_id:
        return
    conn.execute(
        """INSERT INTO edges (source_id, target_id, relation, weight, context)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(source_id, target_id, relation) DO UPDATE SET
               weight = MIN(1.0, MAX(edges.weight, excluded.weight) + 0.05),
               context = COALESCE(excluded.context, edges.context)""",
        (source_id, target_id, relation, weight, context),
    )


def log_episodic_event(
    conn: sqlite3.Connection,
    session_id: str,
    actor: str,
    content: str,
    event_type: str = "dialogue",
    target: Optional[str] = None,
    step_index: Optional[int] = None,
    timestamp: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
) -> int:
    ts = timestamp or now_str()
    salience, valence = compute_salience(content, role=actor)
    ctx_json = json.dumps(context, ensure_ascii=False) if context else None
    cur = conn.execute(
        """INSERT INTO episodic_buffer
           (session_id, step_index, timestamp, event_type, actor, target, content,
            emotional_valence, salience, context, consolidated, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
        (session_id, step_index, ts, event_type, actor, target, content, valence, salience, ctx_json, ts),
    )
    return int(cur.lastrowid)


def ping_memoryd(payload: Optional[Dict[str, Any]] = None) -> bool:
    """Best-effort Unix socket notification to associative-memoryd."""
    if not os.path.exists(DAEMON_SOCK):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            s.connect(DAEMON_SOCK)
            msg = json.dumps(payload or {"cmd": "reload"}) + "\n"
            s.sendall(msg.encode("utf-8"))
        return True
    except Exception:
        return False


def spreading_activation(
    conn: sqlite3.Connection,
    seed_scores: Dict[int, float],
    steps: int = 2,
    decay: float = 0.55,
) -> Dict[int, float]:
    """Run Personalized PageRank / spreading activation over graph edges."""
    if not seed_scores:
        return {}
    scores = dict(seed_scores)
    edges = conn.execute("SELECT source_id, target_id, weight FROM edges").fetchall()
    adj: Dict[int, List[Tuple[int, float]]] = {}
    for e in edges:
        w = float(e["weight"] or 0.5)
        adj.setdefault(int(e["source_id"]), []).append((int(e["target_id"]), w))
        adj.setdefault(int(e["target_id"]), []).append((int(e["source_id"]), w * 0.8))

    frontier = dict(seed_scores)
    for _ in range(steps):
        next_frontier: Dict[int, float] = {}
        for nid, act in frontier.items():
            neighbors = adj.get(nid, [])
            if not neighbors:
                continue
            norm = sum(w for _, w in neighbors) or 1.0
            for target_id, w in neighbors:
                delta = act * decay * (w / norm)
                if delta > 0.01:
                    next_frontier[target_id] = next_frontier.get(target_id, 0.0) + delta
                    scores[target_id] = scores.get(target_id, 0.0) + delta
        frontier = next_frontier
        if not frontier:
            break
    return scores


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    query_vec: Optional[np.ndarray] = None,
    top_nodes: int = 5,
    top_episodes: int = 4,
    top_messages: int = 4,
) -> Dict[str, Any]:
    """Hybrid FTS5 + Vector Cosine + Spreading Activation search."""
    fts_q = sanitize_fts_query(query)
    seed_scores: Dict[int, float] = {}

    if fts_q:
        try:
            rows = conn.execute(
                """SELECT n.id, n.salience, bm25(nodes_fts) AS rank
                   FROM nodes_fts
                   JOIN nodes n ON n.id = nodes_fts.rowid
                   WHERE nodes_fts MATCH ?
                   ORDER BY rank LIMIT 15""",
                (fts_q,),
            ).fetchall()
            for r in rows:
                bm = max(0.1, -float(r["rank"]))
                seed_scores[int(r["id"])] = seed_scores.get(int(r["id"]), 0.0) + bm * (
                    0.5 + 0.05 * float(r["salience"])
                )
        except sqlite3.OperationalError:
            pass

    if query_vec is not None:
        emb_rows = conn.execute(
            "SELECT target_id, vector FROM embeddings WHERE target_type = 'node' AND model = ?",
            (EMBED_MODEL,),
        ).fetchall()
        for er in emb_rows:
            vec = unpack_vector(er["vector"])
            if vec.shape == query_vec.shape:
                sim = float(np.dot(query_vec, vec))
                if sim > 0.35:
                    nid = int(er["target_id"])
                    seed_scores[nid] = seed_scores.get(nid, 0.0) + sim * 2.5

    activated = spreading_activation(conn, seed_scores, steps=2)
    sorted_node_ids = [
        nid for nid, _ in sorted(activated.items(), key=lambda x: x[1], reverse=True)[:top_nodes]
    ]
    nodes_out: List[Dict[str, Any]] = []
    if sorted_node_ids:
        placeholders = ",".join("?" for _ in sorted_node_ids)
        rows = conn.execute(
            f"SELECT id, name, category, summary, salience FROM nodes WHERE id IN ({placeholders})",
            sorted_node_ids,
        ).fetchall()
        row_map = {int(r["id"]): dict(r) for r in rows}
        for nid in sorted_node_ids:
            if nid in row_map:
                item = row_map[nid]
                item["activation"] = round(activated[nid], 3)
                nodes_out.append(item)

    episodes_out: List[Dict[str, Any]] = []
    seen_ep_ids = set()
    if fts_q:
        try:
            ep_rows = conn.execute(
                """SELECT e.id, e.date, e.title, e.content, e.emotion, e.salience, bm25(episodes_fts) AS rank
                   FROM episodes_fts
                   JOIN episodes e ON e.id = episodes_fts.rowid
                   WHERE episodes_fts MATCH ?
                   ORDER BY rank LIMIT ?""",
                (fts_q, top_episodes),
            ).fetchall()
            for r in ep_rows:
                d = dict(r)
                d["score"] = round(max(0.1, -float(r["rank"])), 3)
                episodes_out.append(d)
                seen_ep_ids.add(int(r["id"]))
        except sqlite3.OperationalError:
            pass

    if query_vec is not None:
        ep_embs = conn.execute(
            "SELECT target_id, vector FROM embeddings WHERE target_type = 'episode' AND model = ?",
            (EMBED_MODEL,),
        ).fetchall()
        scored_eps: List[Tuple[float, int]] = []
        for er in ep_embs:
            eid = int(er["target_id"])
            if eid in seen_ep_ids:
                continue
            vec = unpack_vector(er["vector"])
            if vec.shape == query_vec.shape:
                sim = float(np.dot(query_vec, vec))
                if sim > 0.42:
                    scored_eps.append((sim, eid))
        scored_eps.sort(reverse=True)
        for sim, eid in scored_eps[:top_episodes]:
            r = conn.execute(
                "SELECT id, date, title, content, emotion, salience FROM episodes WHERE id = ?",
                (eid,),
            ).fetchone()
            if r:
                d = dict(r)
                d["score"] = round(sim, 3)
                episodes_out.append(d)

    buffer_out: List[Dict[str, Any]] = []
    if fts_q:
        try:
            buf_rows = conn.execute(
                """SELECT b.id, b.session_id, b.timestamp, b.actor, b.target, b.content, b.salience
                   FROM episodic_buffer_fts
                   JOIN episodic_buffer b ON b.id = episodic_buffer_fts.rowid
                   WHERE episodic_buffer_fts MATCH ?
                   ORDER BY b.id DESC LIMIT 6""",
                (fts_q,),
            ).fetchall()
            buffer_out = [dict(r) for r in buf_rows]
        except sqlite3.OperationalError:
            pass

    messages_out: List[Dict[str, Any]] = []
    if fts_q:
        try:
            msg_rows = conn.execute(
                """SELECT m.id, m.session_id, m.timestamp, m.sender, m.content
                   FROM messages_fts
                   JOIN messages m ON m.id = messages_fts.rowid
                   WHERE messages_fts MATCH ?
                   ORDER BY m.id DESC LIMIT ?""",
                (fts_q, top_messages),
            ).fetchall()
            messages_out = [dict(r) for r in msg_rows]
        except sqlite3.OperationalError:
            pass

    return {
        "nodes": nodes_out,
        "episodes": episodes_out[:top_episodes],
        "buffer": buffer_out,
        "messages": messages_out,
    }


def _iso_to_local_str(iso_str: str) -> str:
    if not iso_str:
        return now_str()
    try:
        clean = iso_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(clean)
        if dt.tzinfo is not None:
            dt = dt.astimezone()
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return iso_str[:19].replace("T", " ")


def parse_antigravity_transcript(path: Path) -> List[Dict[str, Any]]:
    """Parse Antigravity transcript.jsonl into normalized message dicts."""
    turns: List[Dict[str, Any]] = []
    session_id = path.parent.parent.parent.name if path.parent.name == "logs" else path.parent.name
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                ts = _iso_to_local_str(ev.get("timestamp", ""))
                role = ev.get("role") or ev.get("type") or ""
                content = ""
                if isinstance(ev.get("text"), str):
                    content = ev["text"]
                elif isinstance(ev.get("content"), str):
                    content = ev["content"]
                elif isinstance(ev.get("userInput"), str):
                    content = ev["userInput"]
                    role = "user"
                elif isinstance(ev.get("response"), str):
                    content = ev["response"]
                    role = "assistant"
                if not content or not content.strip():
                    continue
                sender = USER_NAME if role in ("user", "human", "USER") else AGENT_NAME
                turns.append(
                    {
                        "session_id": session_id,
                        "step_index": int(ev.get("stepIndex", idx)),
                        "timestamp": ts,
                        "sender": sender,
                        "content": content.strip(),
                    }
                )
    except Exception:
        pass
    return turns


def parse_claude_code_transcript(path: Path) -> List[Dict[str, Any]]:
    """Parse Claude Code ~/.claude/projects/**/*.jsonl into normalized message dicts."""
    turns: List[Dict[str, Any]] = []
    session_id = path.stem
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                ev_type = ev.get("type")
                if ev_type not in ("user", "assistant"):
                    continue
                msg = ev.get("message") or {}
                raw_content = msg.get("content", "")
                text = ""
                if isinstance(raw_content, str):
                    text = raw_content
                elif isinstance(raw_content, list):
                    parts = []
                    for block in raw_content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            parts.append(block.get("text", ""))
                    text = "\n".join(p for p in parts if p)
                if not text or not text.strip():
                    continue
                ts = _iso_to_local_str(ev.get("timestamp", ""))
                sender = USER_NAME if ev_type == "user" else AGENT_NAME
                turns.append(
                    {
                        "session_id": session_id,
                        "step_index": idx,
                        "timestamp": ts,
                        "sender": sender,
                        "content": text.strip(),
                    }
                )
    except Exception:
        pass
    return turns


def discover_transcripts(max_age_hours: Optional[int] = None) -> List[Tuple[str, Path]]:
    """Find Antigravity and Claude Code transcript files, optionally filtered by mtime."""
    results: List[Tuple[str, Path]] = []
    cutoff = None
    if max_age_hours is not None:
        cutoff = datetime.now().timestamp() - (max_age_hours * 3600)

    for brain_dir in ANTIGRAVITY_BRAIN_DIRS:
        if not brain_dir.exists():
            continue
        for p in brain_dir.glob("*/.system_generated/logs/transcript.jsonl"):
            if cutoff is None or p.stat().st_mtime >= cutoff:
                results.append(("antigravity", p))

    if CLAUDE_PROJECTS_DIR.exists():
        for p in CLAUDE_PROJECTS_DIR.glob("*/*.jsonl"):
            if p.name.startswith("agent-"):
                continue
            if cutoff is None or p.stat().st_mtime >= cutoff:
                results.append(("claude", p))

    return results
