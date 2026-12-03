"""Incremental & batch transcript indexer for Antigravity and Claude Code."""

import argparse
import json
import os
import sqlite3
from pathlib import Path
from typing import Dict, Optional

from .config import DB_PATH, MEMORY_HOME
from .graph_engine import (
    discover_transcripts,
    get_conn,
    parse_antigravity_transcript,
    parse_claude_code_transcript,
    ping_memoryd,
)

MTIME_CACHE_PATH = MEMORY_HOME / "sync_mtimes.json"


def _load_mtime_cache() -> Dict[str, float]:
    if MTIME_CACHE_PATH.exists():
        try:
            with open(MTIME_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {str(k): float(v) for k, v in data.items()}
        except Exception:
            pass
    return {}


def _save_mtime_cache(cache: Dict[str, float]) -> None:
    try:
        MTIME_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MTIME_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception:
        pass


def sync_transcripts(
    conn: sqlite3.Connection,
    max_age_hours: Optional[int] = 36,
    use_mtime_cache: bool = True,
) -> int:
    """Incrementally index Antigravity & Claude Code transcripts into messages table."""
    files = discover_transcripts(max_age_hours=max_age_hours)
    if not files:
        return 0

    mtimes = _load_mtime_cache() if use_mtime_cache else {}
    inserted = 0
    cache_dirty = False

    for kind, path in files:
        key = str(path)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if use_mtime_cache and mtimes.get(key) == mtime:
            continue

        turns = (
            parse_antigravity_transcript(path)
            if kind == "antigravity"
            else parse_claude_code_transcript(path)
        )
        if not turns:
            mtimes[key] = mtime
            cache_dirty = True
            continue

        sid = turns[0]["session_id"]
        row = conn.execute(
            "SELECT COALESCE(MAX(step_index), -1) AS max_step FROM messages WHERE session_id = ?",
            (sid,),
        ).fetchone()
        max_step = int(row["max_step"]) if row else -1

        new_turns = [t for t in turns if int(t["step_index"]) > max_step]
        if new_turns:
            conn.executemany(
                """INSERT INTO messages (session_id, step_index, timestamp, sender, content)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (t["session_id"], t["step_index"], t["timestamp"], t["sender"], t["content"])
                    for t in new_turns
                ],
            )
            inserted += len(new_turns)

        mtimes[key] = mtime
        cache_dirty = True

    if inserted > 0:
        conn.commit()
    if cache_dirty and use_mtime_cache:
        _save_mtime_cache(mtimes)
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Index Antigravity and Claude Code transcripts")
    parser.add_argument("--hours", type=int, default=None, help="Only index files modified in last N hours")
    parser.add_argument("--full", action="store_true", help="Ignore mtime cache and scan all transcripts")
    args = parser.parse_args()

    conn = get_conn(DB_PATH)
    try:
        count = sync_transcripts(
            conn,
            max_age_hours=args.hours,
            use_mtime_cache=not args.full,
        )
        print(f"Indexed {count} new messages.")
    finally:
        conn.close()

    if count > 0:
        ping_memoryd({"cmd": "reload"})


if __name__ == "__main__":
    main()
