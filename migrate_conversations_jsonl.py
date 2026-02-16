#!/usr/bin/env python3
"""Split shared conversations.jsonl into bot-specific files."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "telegram_bots_config.json"
CHAT_LOGS_ROOT = REPO_ROOT / "chat_logs"
DEFAULT_SOURCE = CHAT_LOGS_ROOT / "conversations.jsonl"
DEFAULT_PERSONAS_ROOT = REPO_ROOT / "personas"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""


def _norm(text: str) -> str:
    return (text or "").replace("\r\n", "\n").strip()


@dataclass(frozen=True)
class BotProfile:
    bot_id: str
    prompts: tuple[str, ...]


def _read_candidate_prompts(bot_id: str, cfg: dict[str, Any], personas_root: Path) -> list[str]:
    prompts: list[str] = []

    for agent in cfg.get("agents") or []:
        if (agent.get("id") or "").strip() != bot_id:
            continue
        pt = _norm(agent.get("persona_text") or "")
        if pt:
            prompts.append(pt)

        persona_filename = (agent.get("persona_filename") or "").strip()
        if persona_filename:
            candidate_paths = [
                personas_root / bot_id / persona_filename,
                REPO_ROOT / persona_filename,
            ]
            for path in candidate_paths:
                text = _read_text(path)
                if text:
                    prompts.append(text)
                    break
        break

    bot_persona_dir = personas_root / bot_id
    if bot_persona_dir.is_dir():
        for path in sorted(bot_persona_dir.iterdir()):
            if not path.is_file():
                continue
            text = _read_text(path)
            if text:
                prompts.append(text)

    state_path = CHAT_LOGS_ROOT / bot_id / "qx_states.json"
    state = _load_json(state_path) or {}
    for _, v in state.items():
        if not isinstance(v, dict):
            continue
        cp = _norm(v.get("character_prompt") or "")
        if cp:
            prompts.append(cp)

    return prompts


def _load_bot_profiles(cfg_path: Path, personas_root: Path) -> list[BotProfile]:
    cfg = _load_json(cfg_path) or {}
    agents = cfg.get("agents") or []

    bot_ids: list[str] = []
    for agent in agents:
        bot_id = _norm(agent.get("id") or "")
        if bot_id and bot_id not in bot_ids:
            bot_ids.append(bot_id)

    if personas_root.exists():
        for p in sorted(personas_root.iterdir()):
            if p.is_dir() and p.name not in bot_ids:
                bot_ids.append(p.name)

    out: list[BotProfile] = []
    for bot_id in bot_ids:
        prompts = []
        seen = set()
        for prompt in _read_candidate_prompts(bot_id, cfg, personas_root):
            p = _norm(prompt)
            if not p or p in seen:
                continue
            seen.add(p)
            prompts.append(p)
        if prompts:
            out.append(BotProfile(bot_id=bot_id, prompts=tuple(prompts)))

    return out


def _build_signature_map(
    profiles: list[BotProfile],
    prefix_len: int,
) -> tuple[dict[str, str], dict[str, str], set[str]]:
    exact: dict[str, str] = {}
    prefix: dict[str, str] = {}
    bot_set = {p.bot_id for p in profiles}

    for profile in profiles:
        for prompt in profile.prompts:
            exact[prompt] = profile.bot_id
            if len(prompt) >= prefix_len:
                pref = _norm(prompt[:prefix_len])
                if pref and pref not in prefix:
                    prefix[pref] = profile.bot_id

    return exact, prefix, bot_set


def _deduce_target(
    character_prompt: str,
    exact: dict[str, str],
    prefix: dict[str, str],
    known_bots: set[str],
) -> tuple[str, str]:
    cp = _norm(character_prompt)
    if not cp:
        return "unmatched", "empty_character_prompt"

    if cp in exact:
        return exact[cp], "exact_prompt"

    for pref_len in (240, 200, 180, 160, 140, 120, 100, 80, 60):
        if len(cp) < pref_len:
            continue
        hit = prefix.get(_norm(cp[:pref_len]))
        if hit and hit in known_bots:
            return hit, f"prefix_{pref_len}"

    return "unmatched", "unmatched"


def _parse_source(
    source: Path,
    exact: dict[str, str],
    prefix: dict[str, str],
    known_bots: set[str],
) -> tuple[dict[str, list[str]], Counter[str], Counter[str]]:
    buckets: dict[str, list[str]] = defaultdict(list)
    matched = Counter()
    reasons = Counter()

    if not source.exists():
        return buckets, matched, reasons

    with source.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line:
                continue
            try:
                rec = json.loads(line)
                target, reason = _deduce_target(
                    rec.get("character_prompt") or "",
                    exact=exact,
                    prefix=prefix,
                    known_bots=known_bots,
                )
            except Exception:
                target, reason = "unmatched", "invalid_json"

            if target not in known_bots and target != "unmatched":
                target, reason = "unmatched", "unmatched"

            buckets[target].append(line)
            matched[target] += 1
            reasons[reason] += 1

    return buckets, matched, reasons


def _existing_lines_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return {ln.rstrip("\n") for ln in f if ln.rstrip("\n")}
    except Exception:
        return set()


def _write_report(
    source: Path,
    buckets: dict[str, list[str]],
    matched: Counter[str],
    reasons: Counter[str],
    execute: bool,
    remove_source: bool,
) -> None:
    print(f"Source: {source}")
    print(f"Buckets: { {k: len(v) for k, v in buckets.items()} }")
    print(f"Total parsed lines: {sum(len(v) for v in buckets.values())}")
    print(f"Match reasons: {dict(reasons)}")
    print(f"By target: {dict(matched)}")
    print(f"Mode: {'execute' if execute else 'dry-run'}")
    if execute and remove_source:
        print("Source file will be emptied after successful migration.")
    elif execute:
        print("Source file will be kept intact.")


def _backup(paths: list[Path], root: Path) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    backup_root = root / "backup" / f"migrate_conversations_{ts}"
    backup_root.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if not path.exists():
            continue
        dst = backup_root / path.relative_to(REPO_ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
    return backup_root


def _apply_buckets(
    source: Path,
    buckets: dict[str, list[str]],
    execute: bool,
    remove_source: bool,
    confirm_remove: bool = False,
) -> None:
    if not execute:
        return

    to_backup = [source]
    for bot_id in buckets:
        to_backup.append(CHAT_LOGS_ROOT / bot_id / "conversations.jsonl")

    backup = _backup(to_backup, REPO_ROOT)
    print(f"Backup: {backup}")

    for bot_id, lines in buckets.items():
        if bot_id == "unmatched":
            dst = CHAT_LOGS_ROOT / "unmatched_conversations.jsonl"
        else:
            dst = CHAT_LOGS_ROOT / bot_id / "conversations.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        existing = _existing_lines_set(dst)
        with dst.open("a", encoding="utf-8") as f:
            for line in lines:
                if line in existing:
                    continue
                f.write(line + "\n")
                existing.add(line)

    if remove_source:
        if not confirm_remove:
            yes = input("Clear source file /Users/leiyang/Desktop/Coding/telegramBOT/chat_logs/conversations.jsonl? [y/N]: ").strip().lower()
            if yes != "y":
                print("Source file was kept. (pass --yes to force clear)")
                return
        source.write_text("", encoding="utf-8")


def migrate(
    source: Path,
    cfg: Path,
    personas_root: Path,
    execute: bool,
    prefix_len: int,
    remove_source: bool,
    confirm_remove: bool = False,
) -> None:
    profiles = _load_bot_profiles(cfg, personas_root)
    if not profiles:
        print("No bot profiles loaded. Nothing to do.")
        return

    exact, prefix, known_bots = _build_signature_map(profiles=profiles, prefix_len=prefix_len)
    buckets, matched, reasons = _parse_source(source, exact=exact, prefix=prefix, known_bots=known_bots)
    _write_report(source, buckets, matched, reasons, execute, remove_source)
    _apply_buckets(
        source=source,
        buckets=buckets,
        execute=execute,
        remove_source=remove_source,
        confirm_remove=confirm_remove,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split shared conversations.jsonl into bot-specific conversation logs.")
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Source conversations.jsonl path (default: chat_logs/conversations.jsonl).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="telegram_bots_config.json path (default: telegram_bots_config.json).",
    )
    parser.add_argument(
        "--personas-root",
        type=Path,
        default=DEFAULT_PERSONAS_ROOT,
        help="Root directory for personas (default: personas/).",
    )
    parser.add_argument("--prefix-len", type=int, default=180, help="Prefix length used for fuzzy matching.")
    parser.add_argument("--apply", action="store_true", help="Apply migration. Without this flag, run in dry-run mode.")
    parser.add_argument(
        "--remove-source",
        action="store_true",
        help="Clear source file after successful migration.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation when clearing source file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    migrate(
        source=args.source,
        cfg=args.config,
        personas_root=args.personas_root,
        execute=bool(args.apply),
        prefix_len=max(40, args.prefix_len),
        remove_source=args.remove_source,
        confirm_remove=args.yes,
    )


if __name__ == "__main__":
    main()
