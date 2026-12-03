# associative-memory

**100% local, zero-Docker persistent memory for Claude Code, Antigravity, and AI coding agents.**

Runs on a single SQLite WAL file and a lightweight RAM daemon, automatically injecting relevant cross-session context before the model generates a token.

> **Setup:** Give this repository URL to your AI agent and say: *"Set up this associative memory system for me."*

> [!TIP]
> **Recommended graph model:** use **`gemini-embedding-2`** as the embedding model for the graph — grab a free API key from [aistudio.google.com](https://aistudio.google.com) (`"embed_provider": "gemini"`). *(Offline FTS5 + PageRank works with zero keys too.)*

---

## Why This Instead of Another Memory MCP

| | `associative-memory` | Typical Memory MCPs |
| :--- | :--- | :--- |
| **Infrastructure** | 1 SQLite file + Python (`numpy`, `httpx`) | Docker, Postgres/Qdrant, Node/cloud stacks |
| **Recall Trigger** | **Automatic** (`SessionStart` / `PreInvocation` / `UserPromptSubmit`) | Passive (only works if the LLM calls a tool) |
| **Retrieval** | Hybrid **FTS5 BM25 + Vector Cosine + 2-hop PageRank** | Flat top-k vector similarity |
| **Forgetting** | **Ebbinghaus salience decay** + episodic consolidation | Append-only bloat |
| **Offline Mode** | `"embed_provider": "none"` (zero API keys) | Usually breaks without an API key |

**Measured footprint** (500 graph nodes / 2,000 messages, 768-dim vectors): `~57 MB` daemon RSS · `~5–6 ms` offline recall · `~61 ms` hybrid recall.

---

## How It Works

```text
Claude Code / Antigravity  (SessionStart / PreInvocation / UserPromptSubmit / Stop)
  └─► amem-hook ──► amem-daemon (Unix socket, vectors + graph in RAM)
                      ├──► SQLite WAL (FTS5 BM25 + Cosine + 2-hop PageRank)
                      └──► amem-consolidate (episodic clustering + Ebbinghaus decay)
```

Example context injected automatically before a turn:

```text
[AMBIENT ASSOCIATIVE MEMORY]
Salient Lore & Context:
- [architecture] auth-service: Migrated session store from Redis to SQLite WAL; keep TTL at 7d.
- [Episode (2026-11-28 · Fixed webhook retry loop)]: Added exponential backoff + idempotency key check.
```

- **Graph + FTS5 + Spreading Activation** (`graph_engine.py`): SQLite WAL storing nodes, edges, episodes, and embeddings with BM25 + cosine + 2-hop Personalized PageRank.
- **RAM Daemon** (`memoryd.py` → `amem-daemon`): Async Unix-socket cache for fast per-turn recall, background embedding, and optional MCP `memory.jsonl` sync.
- **Consolidation & Decay** (`consolidation_daemon.py` → `amem-consolidate`): Clusters `episodic_buffer` into episodes and decays untouched non-core nodes.
- **Universal Hook** (`hook.py` → `amem-hook`): Auto-detects Antigravity and Claude Code payloads.
- **Indexer & CLI** (`indexer.py` → `amem-index`, `recall.py` → `amem-recall`): Incrementally indexes `~/.gemini/antigravity*/brain` and `~/.claude/projects`.

---

## Setup Instructions (For Your AI Agent)

1. **Clone & install** (use a venv if system Python is externally managed):
   ```bash
   git clone https://github.com/TheActualWorld/associative-memory.git ~/.associative-memory/repo
   cd ~/.associative-memory/repo && pip install -e .
   ```
2. **Configure** `~/.associative-memory/config.json` from `config.example.json` and ask the user which embedding provider to use:
   - `gemini` (`gemini-embedding-2`, needs `GEMINI_API_KEY` / `GOOGLE_API_KEY`)
   - `openai` (`text-embedding-3-small`, needs `OPENAI_API_KEY`)
   - `ollama` (`nomic-embed-text`, local)
   - `none` (offline FTS5 + graph, zero API keys)
   Set `"timezone"` (e.g. `"America/New_York"`, `"UTC"`, or `""` for local) and optionally `"mcp_memory_jsonl"`.
3. **Wire hooks** pointing `command` to `amem-hook` (or its full venv path):
   - **Antigravity**: create `plugin.json` and `hooks.json` in `~/.gemini/config/plugins/associative-memory/` using `plugins/antigravity/` as reference.
   - **Claude Code**: merge `SessionStart`, `UserPromptSubmit`, and `Stop` from `plugins/claude/hooks.json` into `~/.claude/settings.json`.
4. **Add global rules**: append `templates/AGENT_MEMORY.md` to `~/.claude/CLAUDE.md` and/or `~/.gemini/GEMINI.md`.
5. **Index & start daemons**: run `amem-index`. On Linux (`systemd --user`), copy `systemd/associative-memoryd.service` and `systemd/associative-consolidate.service` to `~/.config/systemd/user/` (fixing `ExecStart` paths) and run `systemctl --user enable --now associative-memoryd associative-consolidate`. *(If skipped or on macOS, `amem-hook` and `amem-recall` fall back to direct SQLite queries.)*
6. **Verify**:
   ```bash
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   amem-recall "test" || true
   ```
   Pipe a sample hook payload to `amem-hook` to confirm valid JSON output before reporting completion.
