"""Unit & integration tests for associative-memory."""

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ["AMEM_EMBED_PROVIDER"] = "none"

from associative_memory import consolidation_daemon, graph_engine, hook, indexer


class TestAssociativeMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test_graph.db"
        graph_engine.DB_PATH = self.db_path
        hook.DB_PATH = self.db_path
        hook.PREINV_CACHE_FILE = Path(self.tmp.name) / "preinv_cache.json"
        indexer.MTIME_CACHE_PATH = Path(self.tmp.name) / "sync_mtimes.json"
        consolidation_daemon.DB_PATH = self.db_path

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_graph_hybrid_search_and_spreading_activation(self) -> None:
        conn = graph_engine.get_conn(self.db_path)
        n1 = graph_engine.upsert_node(
            conn, "nginx", "infra", "Reverse proxy on port 443", salience=8.0
        )
        n2 = graph_engine.upsert_node(
            conn, "gunicorn", "infra", "Python WSGI worker for backend", salience=7.0
        )
        graph_engine.add_edge(conn, n1, n2, "proxies_to", weight=0.9)
        graph_engine.log_episodic_event(
            conn, "sess-1", "user", "nginx returned 502 bad gateway on gunicorn socket"
        )
        conn.commit()

        res = graph_engine.hybrid_search(conn, "nginx 502")
        conn.close()

        node_names = [n["name"] for n in res["nodes"]]
        self.assertIn("nginx", node_names)
        self.assertIn("gunicorn", node_names)
        self.assertGreaterEqual(len(res["buffer"]), 1)

    def test_consolidation(self) -> None:
        conn = graph_engine.get_conn(self.db_path)
        graph_engine.log_episodic_event(conn, "sess-c1", "user", "fixed database lock error")
        graph_engine.log_episodic_event(conn, "sess-c1", "assistant", "enabled WAL mode")
        conn.commit()
        conn.close()

        count = consolidation_daemon.consolidate_once(self.db_path)
        self.assertEqual(count, 2)

        conn = graph_engine.get_conn(self.db_path, readonly=True)
        eps = conn.execute("SELECT * FROM episodes").fetchall()
        conn.close()
        self.assertEqual(len(eps), 1)

    def test_claude_and_antigravity_hooks(self) -> None:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            hook.handle_payload(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "claude-test-1",
                    "prompt": "check nginx config",
                }
            )
        out_claude = json.loads(buf.getvalue())
        self.assertIn("hookSpecificOutput", out_claude)
        self.assertEqual(out_claude["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            hook.handle_payload(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "agy-test-1",
                    "lastUserInput": "check nginx config",
                }
            )
        out_agy = json.loads(buf2.getvalue())
        self.assertIn("injectSteps", out_agy)
        self.assertGreaterEqual(len(out_agy["injectSteps"]), 1)


if __name__ == "__main__":
    unittest.main()
