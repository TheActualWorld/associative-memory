# associative-memory

**100% local, zero-Docker persistent associative memory for Claude Code, Antigravity, and AI coding agents.**

Unlike passive memory MCPs that wait for the model to remember to call `search_memory` (or require Docker + Postgres + cloud APIs), `associative-memory` runs on a **single SQLite WAL file + a lightweight RAM daemon** and **automatically injects relevant cross-session context** before the model even generates a token.

Give this repository URL to your AI agent and tell it: **"Set up this associative memory system for me."** Everything below gives the agent exact instructions to configure it for your environment without any blind installer scripts.

---

## Why This Instead of Another Memory MCP

| | `associative-memory` | Typical Memory MCPs |
| :--- | :--- | :--- |
| **Infrastructure** | 1 SQLite file + Python (`numpy`, `httpx`) | Docker, Postgres/Qdrant, Node/cloud stacks |
| **Recall Trigger** | **Automatic** (`SessionStart` / `PreInvocation` / `UserPromptSubmit`) | Passive (only works if the LLM calls a tool) |
| **Retrieval** | Hybrid **FTS5 BM25 + Vector Cosine + 2-hop Personalized PageRank** | Flat top-k vector similarity |
| **Forgetting** | **Ebbinghaus salience decay** + episodic consolidation | Append-only bloat |
| **Offline Mode** | `"embed_provider": "none"` (zero API keys, FTS5 + graph) | Usually breaks without an API key |

**Measured footprint** (local benchmark on 500 graph nodes / 2,000 messages, 768-dim vectors):
- **Daemon RSS**: ~57 MB (`amem-daemon`)
- **Offline recall** (`embed_provider: "none"`, FTS5 + graph): ~5–6 ms
- **Hybrid recall** (FTS5 + 768-dim cosine + 2-hop PageRank, local scoring): ~61 ms

---

## How It Works

```text
  Claude Code / Antigravity
     │  (SessionStart / PreInvocation / UserPromptSubmit / Stop)
     ▼
  amem-hook ──► amem-daemon (Unix socket, vectors + graph in RAM)
                    │
                    ├──► SQLite WAL (FTS5 BM25 + Cosine + 2-hop PageRank)
                    └──► amem-consolidate (episodic clustering + Ebbinghaus decay)
```

What gets injected automatically before the model answers on a new turn:

```text
[AMBIENT ASSOCIATIVE MEMORY]
Salient Lore & Context:
- [architecture] auth-service: Migrated session store from Redis to SQLite WAL; keep TTL at 7d.
- [Episode (2026-11-28 · Fixed webhook retry loop)]: Added exponential backoff + idempotency key check.

Active Working Memory:
- [2026-12-03 18:10 · user]: Remember to keep the staging port on 8081 when deploying.
```

1. **Knowledge Graph + FTS5 + Spreading Activation** (`src/associative_memory/graph_engine.py`)
   SQLite (WAL) storing `nodes`, `edges`, `episodes`, `episodic_buffer`, `messages`, and `embeddings`. Queries combine BM25 FTS5 lexical matching, cosine vector similarity, and 2-hop Personalized PageRank spreading activation.
2. **In-Memory Vector & Graph Daemon** (`src/associative_memory/memoryd.py` -> `amem-daemon`)
   Async Unix-socket service caching vectors and graph adjacency in RAM for fast per-turn recall, embedding missing nodes/episodes in the background, and optionally syncing MCP `memory.jsonl`.
3. **Biological Consolidation & Decay** (`src/associative_memory/consolidation_daemon.py` -> `amem-consolidate`)
   Clusters pending `episodic_buffer` turns into consolidated `episodes`, applies Ebbinghaus-style salience decay to untouched non-core nodes, and prunes stale buffer rows.
4. **Universal Lifecycle Hook** (`src/associative_memory/hook.py` -> `amem-hook`)
   Auto-detects **Antigravity** (`SessionStart`, `PreInvocation`) and **Claude Code** (`SessionStart`, `UserPromptSubmit`, `Stop`) hook payloads, injecting recent cross-session dialogue on start and ambient associative memory on every turn.
5. **Transcript Indexer & Recall CLI** (`src/associative_memory/indexer.py` -> `amem-index`, `src/associative_memory/recall.py` -> `amem-recall`)
   Incrementally indexes both Antigravity (`~/.gemini/antigravity*/brain`) and Claude Code (`~/.claude/projects`) transcripts.

---

## Instructions for the AI Agent

If a user pasted this repository link to you, follow these steps to install and wire everything up cleanly for their machine:

### 1. Clone and install the Python package
```bash
git clone https://github.com/TheActualWorld/associative-memory.git ~/.associative-memory/repo
cd ~/.associative-memory/repo
pip install -e .
```
*(Use a virtualenv if the system Python is externally managed, and ensure `amem-hook`, `amem-daemon`, `amem-consolidate`, `amem-recall`, and `amem-index` are on `PATH` or reference their full binary paths in the hook configs below.)*

### 2. Configure `~/.associative-memory/config.json`
Copy `config.example.json` to `~/.associative-memory/config.json` and ask the user which embedding provider they want:
- **Gemini**: `"embed_provider": "gemini"`, `"embed_model": "gemini-embedding-2"` (requires `GEMINI_API_KEY` or `GOOGLE_API_KEY`)
- **OpenAI**: `"embed_provider": "openai"`, `"embed_model": "text-embedding-3-small"` (requires `OPENAI_API_KEY`)
- **Ollama (local)**: `"embed_provider": "ollama"`, `"embed_model": "nomic-embed-text"`
- **Offline (zero API keys)**: `"embed_provider": "none"` (uses FTS5 BM25 + graph spreading activation)

Also set `"timezone"` (e.g. `"America/New_York"`, `"UTC"`, or leave `""` for system local time) and optionally `"mcp_memory_jsonl"` if they use the `memory` MCP server.

### 3. Wire the lifecycle hooks for the user's harness(es)

**For Antigravity (`~/.gemini/config/plugins/associative-memory/`)**:
Create `plugin.json` and `hooks.json` (using `plugins/antigravity/` in this repo as reference) pointing `SessionStart` and `PreInvocation` to `amem-hook` (or its full venv path).

**For Claude Code (`~/.claude/settings.json`)**:
Merge the `SessionStart`, `UserPromptSubmit`, and `Stop` hook entries from `plugins/claude/hooks.json` into `~/.claude/settings.json` under `"hooks"`, pointing `"command"` to `amem-hook` (or its full venv path).

### 4. Add memory instructions to the agent's global rules
Append the contents of `templates/AGENT_MEMORY.md` to the user's global `CLAUDE.md` (`~/.claude/CLAUDE.md`) and/or `GEMINI.md` (`~/.gemini/GEMINI.md`) so the agent knows to use `amem-recall "<query>"` instead of grepping raw transcript files.

### 5. Index existing history & start background daemons
1. Run `amem-index` to import existing Antigravity and Claude Code session transcripts into `~/.associative-memory/graph.db`.
2. If on Linux with `systemd --user`, copy `systemd/associative-memoryd.service` and `systemd/associative-consolidate.service` to `~/.config/systemd/user/` (adjusting `ExecStart` to the actual `amem-daemon` / `amem-consolidate` path), then run:
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now associative-memoryd associative-consolidate
   ```
   *(On macOS or environments without systemd, launch `amem-daemon` and `amem-consolidate` as background services or skip them—`amem-hook` and `amem-recall` automatically fall back to direct SQLite queries if the daemon is not running.)*

### 6. Verify everything works
Run:
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
amem-recall "test" || true
```
And pipe a sample hook payload to `amem-hook` to confirm valid JSON output before reporting completion to the user.
