"""Background consolidation & biological retention-decay daemon."""

import argparse
import signal
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .config import CONSOLIDATION_INTERVAL_SEC, DB_PATH, today_str
from .graph_engine import get_conn, ping_memoryd


def consolidate_once(db_path: Path = DB_PATH) -> int:
    """Consolidate pending episodic_buffer rows into episodes and apply retention decay."""
    if not db_path.exists():
        return 0
    conn = get_conn(db_path)
    consolidated_count = 0
    try:
        rows = conn.execute(
            """SELECT id, session_id, timestamp, actor, content, emotional_valence, salience
               FROM episodic_buffer
               WHERE consolidated = 0
               ORDER BY session_id, id ASC"""
        ).fetchall()

        if rows:
            by_session = {}
            for r in rows:
                by_session.setdefault(r["session_id"], []).append(r)

            for sid, items in by_session.items():
                if len(items) < 2 and float(items[0]["salience"]) < 7.0:
                    continue
                date_part = (items[0]["timestamp"] or today_str())[:10]
                avg_val = sum(float(x["emotional_valence"]) for x in items) / len(items)
                max_sal = max(float(x["salience"]) for x in items)
                emotion = (
                    "triumph" if avg_val > 0.35
                    else "panic" if avg_val < -0.35
                    else "neutral"
                )
                first_snippet = (items[0]["content"] or "").replace("\n", " ")[:60]
                title = f"Session {sid[:8]}: {first_snippet}"
                body = "\n".join(
                    f"[{x['actor']}]: {(x['content'] or '').strip()[:300]}"
                    for x in items[:15]
                )
                conn.execute(
                    """INSERT INTO episodes (date, title, content, emotion, salience)
                       VALUES (?, ?, ?, ?, ?)""",
                    (date_part, title, body, emotion, max_sal),
                )
                ids = [int(x["id"]) for x in items]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"UPDATE episodic_buffer SET consolidated = 1 WHERE id IN ({placeholders})",
                    ids,
                )
                consolidated_count += len(ids)

        # Gentle Ebbinghaus-style salience decay for untouched non-core nodes (>14 days old)
        cutoff = (datetime.now() - timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """UPDATE nodes
               SET salience = MAX(1.0, ROUND(salience * 0.97, 2))
               WHERE salience < 8.5 AND last_accessed < ?""",
            (cutoff,),
        )

        # Prune consolidated episodic_buffer rows older than 30 days
        prune_cutoff = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "DELETE FROM episodic_buffer WHERE consolidated = 1 AND timestamp < ?",
            (prune_cutoff,),
        )
        conn.commit()
    finally:
        conn.close()

    if consolidated_count > 0:
        ping_memoryd({"cmd": "reload"})
    return consolidated_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Associative memory consolidation daemon")
    parser.add_argument("--once", action="store_true", help="Run one consolidation pass and exit")
    args = parser.parse_args()

    if args.once:
        n = consolidate_once()
        print(f"Consolidated {n} episodic events.")
        return

    running = True

    def _stop(*_: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    while running:
        try:
            consolidate_once()
        except Exception:
            pass
        for _ in range(CONSOLIDATION_INTERVAL_SEC):
            if not running:
                break
            time.sleep(1)


if __name__ == "__main__":
    main()
