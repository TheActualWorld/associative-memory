#!/usr/bin/env python3
"""One-shot installer for Antigravity, Claude Code, and user systemd services."""

import argparse
import json
import shutil
from pathlib import Path


def install_config(mem_home: Path) -> None:
    mem_home.mkdir(parents=True, exist_ok=True)
    cfg = mem_home / "config.json"
    example = Path(__file__).parent / "config.example.json"
    if not cfg.exists() and example.exists():
        shutil.copy2(example, cfg)
        print(f"Created {cfg}")


def install_antigravity(hook_cmd: str) -> None:
    plugin_dir = Path.home() / ".gemini" / "config" / "plugins" / "associative-memory"
    plugin_dir.mkdir(parents=True, exist_ok=True)

    plugin_json = {
        "name": "associative-memory",
        "description": "Hybrid vector-graph persistent associative memory and daily cross-session continuity",
    }
    hooks_json = {
        "associative-memory": {
            "SessionStart": [{"type": "command", "command": hook_cmd}],
            "PreInvocation": [{"type": "command", "command": hook_cmd}],
        }
    }
    (plugin_dir / "plugin.json").write_text(json.dumps(plugin_json, indent=2) + "\n")
    (plugin_dir / "hooks.json").write_text(json.dumps(hooks_json, indent=2) + "\n")
    print(f"Installed Antigravity plugin to {plugin_dir}")


def install_claude(hook_cmd: str) -> None:
    claude_dir = Path.home() / ".claude"
    claude_dir.mkdir(parents=True, exist_ok=True)
    settings_path = claude_dir / "settings.json"

    settings = {}
    if settings_path.exists():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except Exception:
            settings = {}

    hooks = settings.setdefault("hooks", {})
    for event in ("SessionStart", "UserPromptSubmit", "Stop"):
        entries = hooks.setdefault(event, [])
        already = any(
            h.get("command") == hook_cmd
            for block in entries
            if isinstance(block, dict)
            for h in block.get("hooks", [])
            if isinstance(h, dict)
        )
        if not already:
            entries.append({"hooks": [{"type": "command", "command": hook_cmd}]})

    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Merged Claude Code hooks into {settings_path}")


def install_systemd() -> None:
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path(__file__).parent / "systemd"
    for unit in ("associative-memoryd.service", "associative-consolidate.service"):
        shutil.copy2(src_dir / unit, unit_dir / unit)
    print(f"Copied systemd user units to {unit_dir}")
    print("Enable with: systemctl --user enable --now associative-memoryd associative-consolidate")


def main() -> None:
    parser = argparse.ArgumentParser(description="Install associative-memory hooks and services")
    parser.add_argument(
        "--target",
        choices=["all", "antigravity", "claude"],
        default="all",
        help="Which harness to configure",
    )
    parser.add_argument("--systemd", action="store_true", help="Install user systemd units")
    parser.add_argument("--hook-cmd", default="amem-hook", help="Command path for hook binary")
    args = parser.parse_args()

    install_config(Path.home() / ".associative-memory")
    if args.target in ("all", "antigravity"):
        install_antigravity(args.hook_cmd)
    if args.target in ("all", "claude"):
        install_claude(args.hook_cmd)
    if args.systemd:
        install_systemd()


if __name__ == "__main__":
    main()
