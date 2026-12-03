"""Central configuration for associative-memory."""

import json
import os
import zoneinfo
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_MEMORY_HOME = Path(
    os.environ.get("ASSOCIATIVE_MEMORY_HOME")
    or (Path.home() / ".associative-memory")
)


def _load_json_config(memory_home: Path) -> Dict[str, Any]:
    cfg_path = Path(
        os.environ.get("ASSOCIATIVE_MEMORY_CONFIG")
        or (memory_home / "config.json")
    )
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


_CFG = _load_json_config(DEFAULT_MEMORY_HOME)


def get_str(key: str, env_key: Optional[str] = None, default: str = "") -> str:
    if env_key and os.environ.get(env_key):
        return os.environ[env_key]
    val = _CFG.get(key)
    return str(val) if val not in (None, "") else default


def get_int(key: str, env_key: Optional[str] = None, default: int = 0) -> int:
    if env_key and os.environ.get(env_key):
        try:
            return int(os.environ[env_key])
        except ValueError:
            pass
    val = _CFG.get(key)
    if val is not None:
        try:
            return int(val)
        except (TypeError, ValueError):
            pass
    return default


def get_float(key: str, env_key: Optional[str] = None, default: float = 0.0) -> float:
    if env_key and os.environ.get(env_key):
        try:
            return float(os.environ[env_key])
        except ValueError:
            pass
    val = _CFG.get(key)
    if val is not None:
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    return default


MEMORY_HOME = DEFAULT_MEMORY_HOME
DB_PATH = Path(
    os.environ.get("ASSOCIATIVE_MEMORY_DB")
    or (MEMORY_HOME / "graph.db")
)

USER_NAME = get_str("user_name", "AMEM_USER_NAME", "user")
AGENT_NAME = get_str("agent_name", "AMEM_AGENT_NAME", "assistant")

_TZ_NAME = get_str("timezone", "AMEM_TIMEZONE", "")
if _TZ_NAME:
    try:
        LOCAL_TZ: tzinfo = zoneinfo.ZoneInfo(_TZ_NAME)
    except Exception:
        LOCAL_TZ = datetime.now().astimezone().tzinfo
else:
    LOCAL_TZ = datetime.now().astimezone().tzinfo


def now_dt() -> datetime:
    return datetime.now(LOCAL_TZ)


def now_str() -> str:
    return now_dt().strftime("%Y-%m-%d %H:%M:%S")


def today_str() -> str:
    return now_dt().strftime("%Y-%m-%d")


DAEMON_SOCK = (
    os.environ.get("ASSOCIATIVE_MEMORY_SOCK")
    or os.path.join(
        os.environ.get("XDG_RUNTIME_DIR") or "/tmp",
        "associative-memoryd.sock",
    )
)

EMBED_PROVIDER = get_str("embed_provider", "AMEM_EMBED_PROVIDER", "gemini").lower()
EMBED_MODEL = get_str("embed_model", "AMEM_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = get_int("embed_dim", "AMEM_EMBED_DIM", 768)
EMBED_TIMEOUT_SEC = get_float("embed_timeout_sec", "AMEM_EMBED_TIMEOUT", 1.6)
OLLAMA_URL = get_str("ollama_url", "AMEM_OLLAMA_URL", "http://127.0.0.1:11434")
PROXY_URL = get_str("proxy_url", "AMEM_PROXY_URL", "")

MCP_MEMORY_JSONL = get_str("mcp_memory_jsonl", "AMEM_MCP_JSONL", "")

DAILY_HISTORY_HOURS = get_int("daily_history_hours", "AMEM_DAILY_HOURS", 36)
MAX_DAILY_CHARS = get_int("max_daily_chars", "AMEM_MAX_DAILY_CHARS", 12000)
CONSOLIDATION_INTERVAL_SEC = get_int(
    "consolidation_interval_sec", "AMEM_CONSOLIDATION_INTERVAL", 1800
)

ANTIGRAVITY_BRAIN_DIRS: List[Path] = [
    Path.home() / ".gemini" / "antigravity-cli" / "brain",
    Path.home() / ".gemini" / "antigravity" / "brain",
]
CLAUDE_PROJECTS_DIR: Path = Path.home() / ".claude" / "projects"

SYNC_REMOTES: List[Dict[str, Any]] = (
    _CFG.get("sync_remotes") if isinstance(_CFG.get("sync_remotes"), list) else []
)
