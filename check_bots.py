#!/usr/bin/env python3
"""Quick diagnostics for bot_1~thought_keeper_bot Telegram runners."""

from __future__ import annotations

import argparse
import json
import py_compile
import time
from pathlib import Path
from typing import List


def _load_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid config format: {path}")
    return data


def _read_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _check_syntax(files: List[Path]) -> tuple[list[str], list[str]]:
    ok_files: list[str] = []
    errors: list[str] = []
    for path in files:
        if not path.exists():
            errors.append(f"{path.name}: file not found")
            continue
        try:
            py_compile.compile(str(path), doraise=True)
            ok_files.append(str(path))
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    return ok_files, errors


def _tail_lines(path: Path, max_lines: int = 200) -> list[str]:
    if not path.exists():
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-max_lines:]
    except Exception:
        return []


def _latest_issue(lines: List[str]) -> str:
    if not lines:
        return "NO_LOG"
    error_markers = [
        ("SyntaxError", "启动崩溃：语法错误（SyntaxError）"),
        ("Traceback", "启动崩溃：抛异常（Traceback）"),
        ("RuntimeError", "运行时错误（RuntimeError）"),
        ("Event loop is closed", "事件循环错误（Event loop is closed）"),
        ("Cannot", "运行报错（Cannot）"),
    ]
    for line in reversed(lines):
        for marker, label in error_markers:
            if marker in line:
                return f"{label}: {line.strip()[:180]}"
    return ""


def _has_running_hint(lines: List[str]) -> bool:
    return any("Starting Telegram polling" in line for line in lines[-80:])


def _stale_text(path: Path, threshold_sec: int) -> str:
    if not path.exists():
        return "missing"
    age = time.time() - path.stat().st_mtime
    if age < threshold_sec:
        return "fresh"
    return f"stale({age/60:.1f}m)"


def _check_agent(
    root: Path,
    chat_log_root: Path,
    env_file: Path,
    bot: dict,
    stale_threshold_min: int,
    tail_lines: int,
) -> None:
    bot_id = (bot.get("id") or "").strip() or "unknown"
    name = (bot.get("name") or "").strip() or "(unnamed)"
    enabled = bool(bot.get("enabled", False))
    log_path = chat_log_root / bot_id / "runner.log"
    workspace = (bot.get("workspace") or "").strip()

    env = _read_env(env_file)
    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    workspace_env = env.get("CHATBOT_WORKSPACE", "").strip()
    logs = _tail_lines(log_path, tail_lines)
    issue = _latest_issue(logs)
    stale = _stale_text(log_path, stale_threshold_min * 60)
    running_hint = _has_running_hint(logs)

    flags: list[str] = []
    if not token:
        flags.append("缺少 TELEGRAM_BOT_TOKEN")
    if workspace and workspace != workspace_env:
        flags.append("env.workspace 与配置不一致")
    if not workspace_env:
        flags.append("缺少 CHATBOT_WORKSPACE")
    if workspace and not (root / workspace).is_dir():
        flags.append(f"配置 workspace 不存在: {workspace}")
    if not log_path.exists():
        flags.append("缺少 runner.log")

    if not flags:
        issue_text = issue or ("running" if running_hint else "no recent start marker")
    else:
        issue_text = "；".join(flags)

    status = "OK"
    if issue:
        status = "ERROR"
    elif flags:
        status = "WARN"
    elif not log_path.exists():
        status = "WARN"
    elif not running_hint:
        status = "WARN"

    print(f"[{bot_id}] {name}")
    print(f"  enabled: {enabled}")
    print(f"  status: {status}")
    print(f"  log: {log_path} ({stale})")
    print(f"  env: {env_file}")
    print(f"  workspace(cfg/env): {workspace or '(none)'} / {workspace_env or '(none)'}")
    print(f"  last issues: {issue_text}")
    if logs:
        print(f"  last lines: {logs[-1][:140]}")
    print("")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="telegram_bots_config.json")
    parser.add_argument("--logs-root", default="chat_logs")
    parser.add_argument("--tail", type=int, default=120)
    parser.add_argument("--stale-min", type=int, default=30)
    parser.add_argument("--only-enabled", action="store_true")
    parser.add_argument("--no-syntax-check", action="store_true", help="Skip syntax checks for shared Python files")
    parser.add_argument("--strict", action="store_true", help="Exit with non-zero if any ERROR")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    config_path = root / args.config
    chat_log_root = root / args.logs_root

    cfg = _load_json(config_path)
    agents = cfg.get("agents", [])
    if not isinstance(agents, list):
        raise SystemExit("Invalid telegram_bots_config.json: agents must be list.")

    overall_ok = True
    print("Bot diagnostics")
    print(f"- config: {config_path}")
    print(f"- logs root: {chat_log_root}")
    print(f"- stale threshold: {args.stale_min}m")
    if not args.no_syntax_check:
        compile_targets = [
            root / "telegram_agent_runner.py",
            root / "dynamic-prompt.py",
            root / "bot3_plot_director.py",
        ]
        _, syntax_errors = _check_syntax(compile_targets)
        if syntax_errors:
            overall_ok = False
            print("- syntax check: FAIL")
            for line in syntax_errors:
                print(f"    {line}")
        else:
            print("- syntax check: PASS")
    print("")

    count = 0
    for bot in agents:
        if not isinstance(bot, dict):
            continue
        if args.only_enabled and not bot.get("enabled", False):
            continue
        bot_id = bot.get("id", "")
        if not bot_id:
            continue
        env_file = root / f".env.{bot_id}"
        _check_agent(root, chat_log_root, env_file, bot, args.stale_min, args.tail)
        count += 1

    if count == 0:
        print("No configured bots found.")
        overall_ok = False

    if args.strict:
        raise SystemExit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
