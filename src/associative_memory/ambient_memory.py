"""Fast ambient associative recall client (queries memoryd with direct SQLite fallback)."""

import json
import os
import socket
from typing import Any, Dict, Optional

from .config import DAEMON_SOCK, DB_PATH, now_str
from .embeddings import EmbeddingClient
from .graph_engine import get_conn, hybrid_search


def query_daemon(payload: Dict[str, Any], timeout: float = 1.8) -> Optional[Dict[str, Any]]:
    if not os.path.exists(DAEMON_SOCK):
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(DAEMON_SOCK)
            s.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            chunks = []
            while True:
                data = s.recv(65536)
                if not data:
                    break
                chunks.append(data)
                if b"\n" in data:
                    break
            raw = b"".join(chunks).decode("utf-8", errors="ignore").strip()
            if raw:
                return json.loads(raw)
    except Exception:
        return None
    return None


def format_recall_results(res: Dict[str, Any]) -> str:
    lines = []
    nodes = res.get("nodes") or []
    episodes = res.get("episodes") or []
    buf = res.get("buffer") or []
    msgs = res.get("messages") or []

    if nodes or episodes:
        lines.append("Salient Lore & Context:")
        for n in nodes[:4]:
            summary = (n.get("summary") or "").replace("\n", " ")[:220]
            lines.append(f"- [{n.get('category', 'node')}] {n.get('name')}: {summary}")
        for ep in episodes[:3]:
            content = (ep.get("content") or "").replace("\n", " ")[:260]
            lines.append(f"- [Episode ({ep.get('date')} · {ep.get('title')})]: {content}")

    if buf:
        lines.append("\nActive Working Memory:")
        for b in buf[:3]:
            txt = (b.get("content") or "").replace("\n", " ")[:180]
            lines.append(f"- [{b.get('timestamp', '')[:16]} · {b.get('actor')}]: {txt}")

    if msgs:
        lines.append("\nVerbatim Archive Recall:")
        for m in msgs[:3]:
            txt = (m.get("content") or "").replace("\n", " ")[:220]
            lines.append(f"- [{m.get('timestamp', '')[:16]} · {m.get('sender')}]: {txt}")

    return "\n".join(lines).strip()


def ambient_recall(
    query_text: str,
    top_nodes: int = 4,
    top_episodes: int = 3,
    top_messages: int = 3,
) -> str:
    if not query_text or len(query_text.strip()) < 2:
        return ""
    resp = query_daemon(
        {
            "cmd": "query",
            "query": query_text,
            "top_nodes": top_nodes,
            "top_episodes": top_episodes,
            "top_messages": top_messages,
        }
    )
    if resp and resp.get("ok"):
        return format_recall_results(resp.get("results") or {})

    if not DB_PATH.exists():
        return ""
    conn = get_conn(DB_PATH, readonly=True)
    try:
        q_vec = EmbeddingClient().embed_sync(query_text, task_type="RETRIEVAL_QUERY", timeout=1.5)
        res = hybrid_search(
            conn,
            query_text,
            query_vec=q_vec,
            top_nodes=top_nodes,
            top_episodes=top_episodes,
            top_messages=top_messages,
        )
        return format_recall_results(res)
    finally:
        conn.close()


def notify_live_turn(
    session_id: str,
    actor: str,
    content: str,
    target: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> None:
    if not content or not content.strip():
        return
    resp = query_daemon(
        {
            "cmd": "ingest",
            "session_id": session_id,
            "actor": actor,
            "target": target,
            "content": content,
            "timestamp": timestamp or now_str(),
        },
        timeout=0.5,
    )
    if resp and resp.get("ok"):
        return
    try:
        from .graph_engine import log_episodic_event

        conn = get_conn(DB_PATH)
        try:
            log_episodic_event(
                conn,
                session_id=session_id,
                actor=actor,
                content=content,
                target=target,
                timestamp=timestamp,
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass
