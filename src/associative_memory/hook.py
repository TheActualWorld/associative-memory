"""Universal lifecycle hook for Antigravity, Claude Code, and generic CLI agents."""

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from .ambient_memory import ambient_recall, notify_live_turn
from .config import (
    AGENT_NAME,
    DAILY_HISTORY_HOURS,
    DB_PATH,
    LOCAL_TZ,
    MAX_DAILY_CHARS,
    MEMORY_HOME,
    USER_NAME,
    now_str,
)
from .graph_engine import (
    get_conn,
    parse_claude_code_transcript,
)
from .indexer import sync_transcripts

PREINV_CACHE_FILE = MEMORY_HOME / "preinv_cache.json"


def _build_daily_history(conn: Any, exclude_session: Optional[str] = None) -> str:
    cutoff = (datetime.now(LOCAL_TZ) - timedelta(hours=DAILY_HISTORY_HOURS)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    rows = conn.execute(
        """SELECT session_id, timestamp, sender, content
           FROM messages
           WHERE timestamp >= ?
           ORDER BY timestamp ASC, id ASC""",
        (cutoff,),
    ).fetchall()

    if not rows:
        return ""

    lines: List[str] = ["[RECENT CONVERSATION HISTORY]"]
    total = 0
    for r in rows:
        if exclude_session and r["session_id"] == exclude_session:
            continue
        ts_short = (r["timestamp"] or "")[11:16]
        content = (r["content"] or "").strip()
        if not content:
            continue
        if len(content) > 500:
            content = content[:500] + "..."
        line = f"[{ts_short}] {r['sender']}: {content}"
        if total + len(line) > MAX_DAILY_CHARS:
            lines.append("... (older turns truncated)")
            break
        lines.append(line)
        total += len(line)

    return "\n".join(lines) if len(lines) > 1 else ""


def _check_dedup_cache(session_id: str, sig: str) -> bool:
    if not session_id:
        return False
    try:
        if PREINV_CACHE_FILE.exists():
            with open(PREINV_CACHE_FILE, "r", encoding="utf-8") as f:
                cache = json.load(f)
            if isinstance(cache, dict) and cache.get(session_id) == sig:
                return True
    except Exception:
        pass
    return False


def _write_dedup_cache(session_id: str, sig: str) -> None:
    if not session_id:
        return
    try:
        PREINV_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        cache: Dict[str, str] = {}
        if PREINV_CACHE_FILE.exists():
            with open(PREINV_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    cache = data
        cache[session_id] = sig
        if len(cache) > 80:
            for k in list(cache.keys())[:-50]:
                cache.pop(k, None)
        with open(PREINV_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception:
        pass


def _emit_antigravity(msg: str = "") -> None:
    if msg:
        print(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}))
    else:
        print(json.dumps({"injectSteps": []}))


def _emit_claude(event_name: str, msg: str = "") -> None:
    if not msg:
        print(json.dumps({}))
        return
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": event_name,
                    "additionalContext": msg,
                }
            }
        )
    )


def handle_payload(meta: Dict[str, Any]) -> None:
    is_claude = "hook_event_name" in meta
    event = meta.get("hook_event_name") if is_claude else meta.get("hookEventName", "SessionStart")

    if os.environ.get("AMEM_SKIP_HOOKS") == "1":
        _emit_claude(event) if is_claude else _emit_antigravity()
        return

    session_id = str(meta.get("session_id") or meta.get("conversationId") or "default")

    # Handle Claude Code Stop hook: ingest assistant turn cleanly
    if is_claude and event == "Stop":
        tpath = meta.get("transcript_path")
        if tpath and Path(tpath).exists():
            conn = get_conn(DB_PATH)
            try:
                sync_transcripts(conn, max_age_hours=24, use_mtime_cache=False)
                turns = parse_claude_code_transcript(Path(tpath))
                if turns and turns[-1]["sender"] == AGENT_NAME:
                    notify_live_turn(
                        session_id=session_id,
                        actor=AGENT_NAME,
                        content=turns[-1]["content"][:1500],
                        target=USER_NAME,
                    )
            finally:
                conn.close()
        _emit_claude("Stop")
        return

    # SessionStart (both Antigravity and Claude Code)
    if event == "SessionStart":
        conn = get_conn(DB_PATH)
        try:
            sync_transcripts(conn, max_age_hours=DAILY_HISTORY_HOURS, use_mtime_cache=True)
            history = _build_daily_history(conn, exclude_session=session_id)
        finally:
            conn.close()

        _emit_claude("SessionStart", history) if is_claude else _emit_antigravity(history)
        return

    # Per-turn associative recall (PreInvocation for Antigravity, UserPromptSubmit for Claude Code)
    if event in ("PreInvocation", "UserPromptSubmit"):
        if os.environ.get("AMEM_SKIP_PREINV") == "1":
            _emit_claude(event) if is_claude else _emit_antigravity()
            return

        user_prompt = str(meta.get("prompt") or meta.get("lastUserInput") or "").strip()
        if not user_prompt:
            _emit_claude(event) if is_claude else _emit_antigravity()
            return

        if not is_claude and _check_dedup_cache(session_id, user_prompt):
            _emit_antigravity()
            return

        conn = get_conn(DB_PATH)
        try:
            sync_transcripts(conn, max_age_hours=DAILY_HISTORY_HOURS, use_mtime_cache=True)
        finally:
            conn.close()

        now_local = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M (%I:%M %p %Z)")
        parts = [f"[CURRENT REAL-TIME: {now_local}]"]

        memories = ambient_recall(user_prompt)
        if memories:
            parts.append(
                f"[AMBIENT ASSOCIATIVE MEMORY]\nRelevant persistent context:\n\n{memories}"
            )

        notify_live_turn(
            session_id=session_id,
            actor=USER_NAME,
            content=user_prompt,
            target=AGENT_NAME,
            timestamp=now_str(),
        )

        if not is_claude:
            _write_dedup_cache(session_id, user_prompt)

        msg = "\n\n".join(parts)
        _emit_claude(event, msg) if is_claude else _emit_antigravity(msg)
        return

    _emit_claude(event) if is_claude else _emit_antigravity()


def main() -> None:
    stdin_data = ""
    try:
        if not sys.stdin.isatty():
            stdin_data = sys.stdin.read()
    except Exception:
        pass

    meta: Dict[str, Any] = {}
    if stdin_data.strip():
        try:
            parsed = json.loads(stdin_data)
            if isinstance(parsed, dict):
                meta = parsed
        except Exception:
            pass

    handle_payload(meta)


if __name__ == "__main__":
    main()
