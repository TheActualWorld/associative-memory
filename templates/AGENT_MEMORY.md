# Associative Memory Instructions

- **No Raw Transcript Crawling**: Never grep or list raw session transcript directories (`~/.claude/projects`, `~/.gemini/antigravity*/brain`).
- **Instant Memory Recall**: When asked to recall past sessions, decisions, configs, or lore, run:
  ```bash
  amem-recall "<query>"
  ```
- **Ambient Context**: `[RECENT CONVERSATION HISTORY]` and `[AMBIENT ASSOCIATIVE MEMORY]` blocks are injected automatically on session start and each user turn.
- **Persistent Graph**: If the `memory` MCP server is enabled, proactively persist important user preferences, architectural decisions, and project facts with `create_entities`, `add_observations`, and `create_relations`.
