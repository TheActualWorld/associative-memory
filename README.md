# associative-memory

Hybrid vector-graph persistent associative memory for **Claude Code**, **Antigravity**, and AI coding agents.

## Architecture (All 5 Layers)

1. **Knowledge Graph + FTS5 + Spreading Activation (`graph_engine.py`)**: SQLite (WAL) storing `nodes`, `edges`, `episodes`, `episodic_buffer`, `messages`, and `embeddings`, queried via BM25 FTS5 + cosine vector similarity + 2-hop Personalized PageRank spreading activation.
2. **In-Memory Daemon (`memoryd.py` / `amem-daemon`)**: Async Unix-socket service caching vectors and graph adjacency in RAM for sub-50ms per-turn recall, embedding missing nodes/episodes in the background, and optionally syncing MCP `memory.jsonl`.
3. **Biological Consolidation (`consolidation_daemon.py` / `amem-consolidate`)**: Clusters pending `episodic_buffer` turns into consolidated `episodes`, applies Ebbinghaus-style salience decay to untouched nodes, and prunes stale buffer rows.
4. **Universal Lifecycle Hook (`hook.py` / `amem-hook`)**: Auto-detects **Antigravity** (`SessionStart`, `PreInvocation`) and **Claude Code** (`SessionStart`, `UserPromptSubmit`, `Stop`) payloads, injecting recent cross-session dialogue on start and ambient associative memory on every turn.
5. **Transcript Indexer & CLI (`indexer.py` / `amem-index`, `recall.py` / `amem-recall`)**: Incrementally indexes both Antigravity (`~/.gemini/antigravity*/brain`) and Claude Code (`~/.claude/projects`) transcripts.

## Quickstart

```bash
pip install -e .
python3 install.py --target all --systemd
```

## Embedding Providers

Set in `~/.associative-memory/config.json` or via env vars:

- **Gemini**: `AMEM_EMBED_PROVIDER=gemini` + `GEMINI_API_KEY`
- **OpenAI**: `AMEM_EMBED_PROVIDER=openai` + `OPENAI_API_KEY`
- **Ollama (local)**: `AMEM_EMBED_PROVIDER=ollama` (`nomic-embed-text`)
- **Offline (zero API keys)**: `AMEM_EMBED_PROVIDER=none` (uses FTS5 BM25 + graph spreading activation)
