"""Persistent async associative memory daemon (Unix socket + RAM vector/graph cache)."""

import asyncio
import json
import os
import signal
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    DAEMON_SOCK,
    DB_PATH,
    EMBED_MODEL,
    MCP_MEMORY_JSONL,
    now_str,
)
from .embeddings import EmbeddingClient
from .graph_engine import (
    add_edge,
    get_conn,
    hybrid_search,
    log_episodic_event,
    pack_vector,
    unpack_vector,
    upsert_node,
)


class MemoryDaemon:
    """In-memory vector & graph cache with background embedding and Unix socket RPC."""

    def __init__(self, db_path: Path = DB_PATH, sock_path: str = DAEMON_SOCK):
        self.db_path = Path(db_path)
        self.sock_path = sock_path
        self.embedder = EmbeddingClient()
        self.node_vecs: Dict[int, np.ndarray] = {}
        self.ep_vecs: Dict[int, np.ndarray] = {}
        self.nodes_meta: Dict[int, Dict[str, Any]] = {}
        self.adj: Dict[int, List[Tuple[int, float]]] = {}
        self._mcp_mtime: float = 0.0
        self._stop_event = asyncio.Event()
        self.stats: Dict[str, Any] = {
            "started_at": now_str(),
            "queries": 0,
            "ingests": 0,
            "reloads": 0,
        }

    def reload_from_db(self) -> None:
        if not self.db_path.exists():
            get_conn(self.db_path).close()
        conn = get_conn(self.db_path, readonly=True)
        try:
            nodes_meta: Dict[int, Dict[str, Any]] = {}
            for r in conn.execute(
                "SELECT id, name, category, summary, salience, access_count FROM nodes"
            ).fetchall():
                nodes_meta[int(r["id"])] = dict(r)

            adj: Dict[int, List[Tuple[int, float]]] = {}
            for e in conn.execute("SELECT source_id, target_id, weight FROM edges").fetchall():
                w = float(e["weight"] or 0.5)
                adj.setdefault(int(e["source_id"]), []).append((int(e["target_id"]), w))
                adj.setdefault(int(e["target_id"]), []).append((int(e["source_id"]), w * 0.8))

            node_vecs: Dict[int, np.ndarray] = {}
            ep_vecs: Dict[int, np.ndarray] = {}
            for er in conn.execute(
                "SELECT target_type, target_id, vector FROM embeddings WHERE model = ?",
                (EMBED_MODEL,),
            ).fetchall():
                vec = unpack_vector(er["vector"])
                if er["target_type"] == "node":
                    node_vecs[int(er["target_id"])] = vec
                elif er["target_type"] == "episode":
                    ep_vecs[int(er["target_id"])] = vec

            self.nodes_meta = nodes_meta
            self.adj = adj
            self.node_vecs = node_vecs
            self.ep_vecs = ep_vecs
            self.stats["reloads"] += 1
        finally:
            conn.close()

    async def _embed_missing_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self.embedder.is_configured() and self.db_path.exists():
                    conn = get_conn(self.db_path)
                    try:
                        missing_nodes = conn.execute(
                            """SELECT n.id, n.name, n.category, n.summary
                               FROM nodes n
                               LEFT JOIN embeddings e
                                 ON e.target_type = 'node' AND e.target_id = n.id AND e.model = ?
                               WHERE e.id IS NULL
                               LIMIT 10""",
                            (EMBED_MODEL,),
                        ).fetchall()
                        for r in missing_nodes:
                            text = f"[{r['category']}] {r['name']}: {r['summary']}"
                            vec = await self.embedder.embed_async(text, task_type="RETRIEVAL_DOCUMENT")
                            if vec is not None:
                                conn.execute(
                                    """INSERT OR REPLACE INTO embeddings
                                       (target_type, target_id, model, dim, vector)
                                       VALUES ('node', ?, ?, ?, ?)""",
                                    (r["id"], EMBED_MODEL, len(vec), pack_vector(vec)),
                                )
                                self.node_vecs[int(r["id"])] = vec

                        missing_eps = conn.execute(
                            """SELECT ep.id, ep.date, ep.title, ep.content
                               FROM episodes ep
                               LEFT JOIN embeddings e
                                 ON e.target_type = 'episode' AND e.target_id = ep.id AND e.model = ?
                               WHERE e.id IS NULL
                               LIMIT 10""",
                            (EMBED_MODEL,),
                        ).fetchall()
                        for r in missing_eps:
                            text = f"[{r['date']}] {r['title']}: {r['content']}"
                            vec = await self.embedder.embed_async(text, task_type="RETRIEVAL_DOCUMENT")
                            if vec is not None:
                                conn.execute(
                                    """INSERT OR REPLACE INTO embeddings
                                       (target_type, target_id, model, dim, vector)
                                       VALUES ('episode', ?, ?, ?, ?)""",
                                    (r["id"], EMBED_MODEL, len(vec), pack_vector(vec)),
                                )
                                self.ep_vecs[int(r["id"])] = vec
                        conn.commit()
                    finally:
                        conn.close()
            except Exception:
                pass

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=20.0)
            except asyncio.TimeoutError:
                pass

    async def _sync_mcp_jsonl_worker(self) -> None:
        if not MCP_MEMORY_JSONL:
            return
        mcp_path = Path(MCP_MEMORY_JSONL)
        while not self._stop_event.is_set():
            try:
                if mcp_path.exists():
                    mtime = mcp_path.stat().st_mtime
                    if mtime > self._mcp_mtime:
                        self._mcp_mtime = mtime
                        conn = get_conn(self.db_path)
                        try:
                            with open(mcp_path, "r", encoding="utf-8", errors="ignore") as f:
                                for line in f:
                                    line = line.strip()
                                    if not line:
                                        continue
                                    try:
                                        obj = json.loads(line)
                                    except Exception:
                                        continue
                                    if obj.get("type") == "entity":
                                        obs = obj.get("observations") or []
                                        summary = " | ".join(str(x) for x in obs)[:1500]
                                        upsert_node(
                                            conn,
                                            name=obj.get("name", "unknown"),
                                            category=obj.get("entityType", "concept"),
                                            summary=summary or obj.get("name", ""),
                                            salience=6.5,
                                        )
                                    elif obj.get("type") == "relation":
                                        src = conn.execute(
                                            "SELECT id FROM nodes WHERE LOWER(name) = LOWER(?)",
                                            (obj.get("from", ""),),
                                        ).fetchone()
                                        dst = conn.execute(
                                            "SELECT id FROM nodes WHERE LOWER(name) = LOWER(?)",
                                            (obj.get("to", ""),),
                                        ).fetchone()
                                        if src and dst:
                                            add_edge(
                                                conn,
                                                int(src["id"]),
                                                int(dst["id"]),
                                                obj.get("relationType", "related_to"),
                                            )
                            conn.commit()
                        finally:
                            conn.close()
                        self.reload_from_db()
            except Exception:
                pass

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                pass

    async def handle_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        cmd = req.get("cmd", "query")
        if cmd == "ping":
            return {"ok": True, "ts": now_str()}
        if cmd == "stats":
            return {
                "ok": True,
                "nodes": len(self.nodes_meta),
                "node_vecs": len(self.node_vecs),
                "ep_vecs": len(self.ep_vecs),
                **self.stats,
            }
        if cmd == "reload":
            self.reload_from_db()
            return {"ok": True, "reloads": self.stats["reloads"]}
        if cmd == "ingest":
            conn = get_conn(self.db_path)
            try:
                eid = log_episodic_event(
                    conn,
                    session_id=str(req.get("session_id") or "default"),
                    actor=str(req.get("actor") or "user"),
                    content=str(req.get("content") or ""),
                    event_type=str(req.get("event_type") or "dialogue"),
                    target=req.get("target"),
                    timestamp=req.get("timestamp"),
                )
                conn.commit()
                self.stats["ingests"] += 1
                return {"ok": True, "id": eid}
            finally:
                conn.close()
        if cmd == "query":
            q = str(req.get("query") or "").strip()
            if not q:
                return {"ok": True, "results": {"nodes": [], "episodes": [], "buffer": [], "messages": []}}
            self.stats["queries"] += 1
            q_vec = await self.embedder.embed_async(q, task_type="RETRIEVAL_QUERY")
            conn = get_conn(self.db_path, readonly=True)
            try:
                res = hybrid_search(
                    conn,
                    q,
                    query_vec=q_vec,
                    top_nodes=int(req.get("top_nodes", 5)),
                    top_episodes=int(req.get("top_episodes", 4)),
                    top_messages=int(req.get("top_messages", 4)),
                )
                return {"ok": True, "results": res}
            finally:
                conn.close()
        return {"ok": False, "error": f"unknown cmd: {cmd}"}

    async def _client_handler(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=3.0)
            if not raw:
                return
            req = json.loads(raw.decode("utf-8", errors="ignore"))
            resp = await self.handle_request(req)
            writer.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            await writer.drain()
        except Exception as exc:
            try:
                writer.write((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                await writer.drain()
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def serve(self) -> None:
        self.reload_from_db()
        sock_p = Path(self.sock_path)
        sock_p.parent.mkdir(parents=True, exist_ok=True)
        if sock_p.exists():
            sock_p.unlink()

        server = await asyncio.start_unix_server(self._client_handler, path=self.sock_path)
        os.chmod(self.sock_path, 0o600)

        t1 = asyncio.create_task(self._embed_missing_worker())
        t2 = asyncio.create_task(self._sync_mcp_jsonl_worker())
        try:
            await self._stop_event.wait()
        finally:
            server.close()
            await server.wait_closed()
            t1.cancel()
            t2.cancel()
            await self.embedder.aclose()
            if sock_p.exists():
                sock_p.unlink()


def main() -> None:
    daemon = MemoryDaemon()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _shutdown(*_: Any) -> None:
        loop.call_soon_threadsafe(daemon._stop_event.set)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _shutdown)
        except NotImplementedError:
            pass

    try:
        loop.run_until_complete(daemon.serve())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
