"""
Telegram agent runner — ChatBot_OpenClaw (memory, skills, game guide) + Visual Snapshot (/snap), Grok backend.
Requires: TELEGRAM_BOT_TOKEN, XAI_API_KEY in .env
Optional: TELEGRAM_PERSONA_FILE, CHATBOT_WORKSPACE, SKILL_EXEC_ENABLED, MEMORY_SEARCH_ENABLED, OPENAI_API_KEY
"""

import asyncio
import html as html_module
import json
import os
import re
import sys
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path

_script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(_script_dir))

from dotenv import load_dotenv
load_dotenv(_script_dir / ".env")

# Load character persona from TELEGRAM_PERSONA_FILE (path relative to script dir)
_persona_filename = os.environ.get("TELEGRAM_PERSONA_FILE", "").strip()
_persona_path = None
if _persona_filename:
    _persona_path = (_script_dir / _persona_filename).resolve()
    if not _persona_path.exists():
        _persona_path = (_script_dir / "personas" / _persona_filename).resolve()
    if _persona_path.exists():
        try:
            DEFAULT_PERSONA = _persona_path.read_text(encoding="utf-8").strip()
        except Exception:
            DEFAULT_PERSONA = "You are a helpful assistant."
    else:
        DEFAULT_PERSONA = "You are a helpful assistant."
else:
    DEFAULT_PERSONA = "You are a helpful assistant."

# Import ChatBot_OpenClaw (memory, skills, game guide, conversation log)
import ChatBot_OpenClaw as _cb
stream_chat = _cb.stream_chat
_append_conversation_log = _cb._append_conversation_log
_history_to_tuples = _cb._history_to_tuples

# Import run_snap from dynamic-prompt (Visual Snapshot)
import importlib.util
_spec = importlib.util.spec_from_file_location("dynamic_prompt", _script_dir / "dynamic-prompt.py")
_dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dp)
run_snap = _dp.run_snap
CHAT_LOG_DIR = _dp.CHAT_LOG_DIR

# Per-bot state file so each bot has its own chat state (fixes shared Ani persona when switching bots)
_workspace_env = (os.environ.get("CHATBOT_WORKSPACE") or "").strip()
if _workspace_env:
    _bot_id = Path(_workspace_env).name
    TELEGRAM_STATES_FILE = CHAT_LOG_DIR / _bot_id / "qx_states.json"
    TELEGRAM_STATES_FILE.parent.mkdir(parents=True, exist_ok=True)
else:
    TELEGRAM_STATES_FILE = CHAT_LOG_DIR / "qx_states.json"

# --- Configuration HTML (mask secrets: show only set/not set or last 4 chars) ---
_SECRET_KEYS = frozenset({"TELEGRAM_BOT_TOKEN", "XAI_API_KEY", "OPENAI_API_KEY", "GROK_API_KEY", "DASHSCOPE_API_KEY"})


def _mask_env_value(key: str, value: str) -> str:
    if not value:
        return "(not set)"
    if key in _SECRET_KEYS:
        return "***" + value[-4:] if len(value) >= 4 else "***"
    return value


def _build_config() -> dict:
    """Build config dict for QX: env (masked), paths, persona, memory files, snap rules."""
    env_vars = [
        "TELEGRAM_PERSONA_FILE", "TELEGRAM_BOT_TOKEN", "XAI_API_KEY", "CHATBOT_WORKSPACE", "SNAP_NUM_IMAGES",
        "SKILL_EXEC_ENABLED", "SKILL_EXEC_TIMEOUT", "MEMORY_SEARCH_ENABLED", "OPENAI_API_KEY",
        "GROK_CHAT_MODEL", "GROK_API_KEY", "DASHSCOPE_API_KEY",
        "MEMORY_MAX_CONTEXT_CHARS", "MEMORY_FLUSH_HISTORY_TURNS", "MEMORY_FLUSH_ESTIMATED_TOKENS",
        "MEMORY_INDEX_PATH", "MEMORY_EMBEDDING_PROVIDER", "MEMORY_MAX_RESULTS", "MEMORY_MAX_SNIPPET_CHARS",
    ]
    env = {k: _mask_env_value(k, (os.environ.get(k) or "").strip()) for k in env_vars}

    workspace_dir = getattr(_cb, "WORKSPACE_DIR", Path("."))
    mem_md = workspace_dir / "MEMORY.md"
    memory_dir = workspace_dir / "memory"
    paths = {
        "persona_file": str(_persona_path) if _persona_path else "(none; using default)",
        "persona_file_exists": _persona_path.exists() if _persona_path else False,
        "TELEGRAM_STATES_FILE": str(TELEGRAM_STATES_FILE),
        "CHAT_LOG_DIR": str(CHAT_LOG_DIR),
        "WORKSPACE_DIR": str(workspace_dir),
        "MEMORY.md": str(mem_md),
        "memory_dir": str(memory_dir),
        "MEMORY_INDEX_PATH": str(getattr(_cb, "MEMORY_INDEX_PATH", "")),
        "CONVERSATIONS_LOG": str(getattr(_cb, "CONVERSATIONS_LOG", "")),
        "SNAP_LOG_DIR": str(getattr(_dp, "SNAP_LOG_DIR", "")),
        "VSNAPSHOT_DIR": str(getattr(_dp, "VSNAPSHOT_DIR", "")),
        "SNAP_CHARACTER_DESIGN_FILE": str(getattr(_dp, "SNAP_CHARACTER_DESIGN_FILE", "")),
        "story.md": str(CHAT_LOG_DIR / "story.md"),
    }

    persona_preview = (DEFAULT_PERSONA or "").strip()
    if len(persona_preview) > 8000:
        persona_preview = persona_preview[:8000] + "\n\n… (truncated)"

    memory_files = []
    if mem_md.exists():
        try:
            c = mem_md.read_text(encoding="utf-8", errors="replace").strip()
            memory_files.append({"path": str(mem_md), "size": mem_md.stat().st_size, "preview": c[:2000] + ("…" if len(c) > 2000 else "")})
        except Exception:
            memory_files.append({"path": str(mem_md), "size": 0, "preview": "(read error)"})
    else:
        memory_files.append({"path": str(mem_md), "size": 0, "preview": "(file not found)"})
    if memory_dir.is_dir():
        for f in sorted(memory_dir.glob("*.md")):
            try:
                c = f.read_text(encoding="utf-8", errors="replace").strip()
                memory_files.append({"path": str(f), "size": f.stat().st_size, "preview": c[:2000] + ("…" if len(c) > 2000 else "")})
            except Exception:
                memory_files.append({"path": str(f), "size": 0, "preview": "(read error)"})

    memory_rules = {
        "MEMORY_EXTRACT_SYSTEM": getattr(_cb, "MEMORY_EXTRACT_SYSTEM", ""),
        "REMEMBER_TRIGGER_PHRASES": getattr(_cb, "REMEMBER_TRIGGER_PHRASES", ()),
        "MEMORY_MAX_CONTEXT_CHARS": getattr(_cb, "MEMORY_MAX_CONTEXT_CHARS", ""),
        "MEMORY_FLUSH_HISTORY_TURNS": getattr(_cb, "MEMORY_FLUSH_HISTORY_TURNS", ""),
        "MEMORY_FLUSH_ESTIMATED_TOKENS": getattr(_cb, "MEMORY_FLUSH_ESTIMATED_TOKENS", ""),
    }

    snap_char_design = ""
    snap_char_path = getattr(_dp, "SNAP_CHARACTER_DESIGN_FILE", None)
    if snap_char_path and Path(snap_char_path).exists():
        try:
            snap_char_design = Path(snap_char_path).read_text(encoding="utf-8", errors="replace").strip()
            if len(snap_char_design) > 4000:
                snap_char_design = snap_char_design[:4000] + "\n\n… (truncated)"
        except Exception:
            snap_char_design = "(read error)"
    story_path = CHAT_LOG_DIR / "story.md"
    story_preview = ""
    if story_path.exists():
        try:
            story_content = story_path.read_text(encoding="utf-8", errors="replace").strip()
            story_preview = story_content[:2000] + ("…" if len(story_content) > 2000 else "")
        except Exception:
            story_preview = "(read error)"

    snap_rules = {
        "SNAP_NUM_IMAGES": getattr(_dp, "SNAP_NUM_IMAGES", ""),
        "SNAP_MAX_TURNS": getattr(_dp, "SNAP_MAX_TURNS", ""),
        "SNAP_SUMMARY_PROMPT": getattr(_dp, "SNAP_SUMMARY_PROMPT", ""),
        "SNAP_SCENE_SYSTEM": getattr(_dp, "SNAP_SCENE_SYSTEM", ""),
        "SNAP_SAFETY_REWRITE_PROMPT": getattr(_dp, "SNAP_SAFETY_REWRITE_PROMPT", ""),
        "SNAP_STORY_SYSTEM": getattr(_dp, "SNAP_STORY_SYSTEM", ""),
        "SNAP_THREE_ILLUST_SYSTEM_FOUR_LINES": getattr(_dp, "SNAP_THREE_ILLUST_SYSTEM_FOUR_LINES", ""),
        "SNAP_THREE_ILLUST_SYSTEM_THREE_LINES": getattr(_dp, "SNAP_THREE_ILLUST_SYSTEM_THREE_LINES", ""),
        "SNAP_IMAGE_STYLE": getattr(_dp, "SNAP_IMAGE_STYLE", ""),
        "XAI_IMAGINE_URL": getattr(_dp, "XAI_IMAGINE_URL", ""),
        "XAI_IMAGINE_MODEL": getattr(_dp, "XAI_IMAGINE_MODEL", ""),
        "SNAP_CHARACTER_DESIGN_FILE_content": snap_char_design or "(file not found or empty)",
        "story.md_preview": story_preview or "(file not found or empty)",
    }

    commands = {
        "/start": "Welcome message; lists /snap.",
        "/snap": f"Generate Visual Snapshot (story + {_dp.SNAP_NUM_IMAGES} images) from the last 2 turns + context.",
        "/clear": "Clear this chat's history and global long-term memory (MEMORY.md, memory/*.md, vector index).",
    }

    return {
        "env": env,
        "paths": paths,
        "commands": commands,
        "persona_preview": persona_preview,
        "memory_files": memory_files,
        "memory_rules": memory_rules,
        "snap_rules": snap_rules,
    }


def _render_config_html(config: dict) -> str:
    """Render config dict to a single HTML string."""
    def esc(s: str) -> str:
        return html_module.escape(str(s))

    lines = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Telegram Agent Configuration</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:1rem;max-width:900px;}",
        "h1{font-size:1.25rem;} h2{font-size:1rem;margin-top:1.25rem;}",
        "pre,code{background:#f0f0f0;padding:0.25rem 0.5rem;overflow-x:auto;font-size:0.875rem;}",
        "pre{white-space:pre-wrap;word-break:break-word;}</style></head><body>",
        "<h1>Telegram Agent Configuration</h1>",
        "<p>Generated at startup. Re-run telegram_agent_runner.py to refresh.</p>",
    ]

    lines.append("<h2>Environment</h2><table border='1' cellpadding='4' style='border-collapse:collapse;'>")
    for k, v in config["env"].items():
        lines.append(f"<tr><td><code>{esc(k)}</code></td><td><code>{esc(v)}</code></td></tr>")
    lines.append("</table>")

    lines.append("<h2>Paths</h2><table border='1' cellpadding='4' style='border-collapse:collapse;'>")
    for k, v in config["paths"].items():
        lines.append(f"<tr><td><code>{esc(k)}</code></td><td><code>{esc(v)}</code></td></tr>")
    lines.append("</table>")

    lines.append("<h2>Telegram commands</h2><table border='1' cellpadding='4' style='border-collapse:collapse;'>")
    for cmd, desc in config.get("commands", {}).items():
        lines.append(f"<tr><td><code>{esc(cmd)}</code></td><td>{esc(desc)}</td></tr>")
    lines.append("</table>")

    lines.append("<h2>System prompt (persona)</h2>")
    lines.append(f"<pre>{esc(config['persona_preview'])}</pre>")

    lines.append("<h2>Memory</h2>")
    lines.append("<h3>Memory rules</h3><table border='1' cellpadding='4' style='border-collapse:collapse;'>")
    for k, v in config["memory_rules"].items():
        disp = str(v)[:500] + ("…" if len(str(v)) > 500 else "")
        lines.append(f"<tr><td><code>{esc(k)}</code></td><td><pre>{esc(disp)}</pre></td></tr>")
    lines.append("</table>")
    lines.append("<h3>Memory files</h3>")
    for m in config["memory_files"]:
        lines.append(f"<p><strong>{esc(m['path'])}</strong> (size: {m['size']})</p><pre>{esc(m['preview'])}</pre>")

    lines.append("<h2>/snap rules</h2>")
    for k, v in config["snap_rules"].items():
        disp = str(v)[:2000] + ("…" if len(str(v)) > 2000 else "")
        lines.append(f"<p><strong>{esc(k)}</strong></p><pre>{esc(disp)}</pre>")

    lines.append("</body></html>")
    return "\n".join(lines)


def _run_config_browser():
    """Daemon: build config, write qx_config.html, open in browser."""
    try:
        config = _build_config()
        html = _render_config_html(config)
        CHAT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        out_path = CHAT_LOG_DIR / "qx_config.html"
        out_path.write_text(html, encoding="utf-8")
        time.sleep(0.3)
        webbrowser.open(out_path.as_uri())
    except Exception:
        pass


def _load_states() -> dict:
    """Load persisted chat states from JSON. Returns {chat_id: {history, character_prompt}} with int keys."""
    if not TELEGRAM_STATES_FILE.exists():
        return {}
    try:
        with open(TELEGRAM_STATES_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return {}
        out = {}
        for k, v in raw.items():
            if not isinstance(v, dict):
                continue
            history = v.get("history")
            if not isinstance(history, list):
                history = []
            prompt = (v.get("character_prompt") or "").strip() or DEFAULT_PERSONA
            if prompt == "You are a helpful assistant.":
                prompt = DEFAULT_PERSONA
            try:
                cid = int(k)
            except (TypeError, ValueError):
                continue
            last_snap = v.get("last_snap_entry_count")
            if last_snap is not None and not isinstance(last_snap, int):
                last_snap = None
            out[cid] = {"history": history, "character_prompt": prompt, "last_snap_entry_count": last_snap}
        return out
    except Exception:
        return {}


def _save_states() -> None:
    """Write user_states to JSON (chat_id as string keys)."""
    try:
        CHAT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        raw = {}
        for cid, state in user_states.items():
            raw[str(cid)] = {
                "history": state.get("history", []),
                "character_prompt": state.get("character_prompt") or "",
                "last_snap_entry_count": state.get("last_snap_entry_count"),
            }
        with open(TELEGRAM_STATES_FILE, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=0)
    except Exception:
        pass


from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from telegram.error import NetworkError

user_states = {}
user_states.update(_load_states())

TELEGRAM_MAX_MESSAGE_LENGTH = 4096
TELEGRAM_MAX_CAPTION_LENGTH = 1024
TELEGRAM_SEND_TIMEOUT_SEC = float(os.environ.get("TELEGRAM_SEND_TIMEOUT_SEC", "20").strip() or 20)


def _log(msg: str) -> None:
    """Write a short runner status line for debugging."""
    print(f"[runner] {msg}", flush=True)


async def send_text_chunked(bot, chat_id: int, text: str) -> None:
    """Send text in chunks if it exceeds Telegram's 4096 char limit."""
    if not text:
        return
    for i in range(0, len(text), TELEGRAM_MAX_MESSAGE_LENGTH):
        chunk = text[i : i + TELEGRAM_MAX_MESSAGE_LENGTH]
        try:
            await asyncio.wait_for(
                bot.send_message(chat_id, chunk),
                timeout=TELEGRAM_SEND_TIMEOUT_SEC,
            )
        except Exception as e:  # noqa: BLE001
            _log(f"send_text failed for chat {chat_id}: {e}")
            return


def get_state(chat_id: int):
    if chat_id not in user_states:
        user_states[chat_id] = {"history": [], "character_prompt": DEFAULT_PERSONA, "last_snap_entry_count": None}
    return user_states[chat_id]


def _is_company_research_intent(text: str) -> bool:
    lower = (text or "").lower()
    if not lower:
        return False
    research_triggers = (
        "company research",
        "research report",
        "due diligence",
        "dd report",
        "invest memo",
        "investment memo",
        "公司研究",
        "尽调",
        "研究报告",
        "投研",
    )

    # Normal knowledge questions should stay in chat mode.
    knowledge_prompts = (
        "what do you know",
        "do you know",
        "can you tell me",
        "你知道",
        "你了解",
        "你能告诉",
        "tell me about",
        "是什么",
    )
    if any(p in lower for p in knowledge_prompts):
        # "what do you know about InWorld AI" should remain normal chat.
        return False

    if not any(t in lower for t in research_triggers):
        return False

    # Only launch skill when research intent includes an explicit action phrase.
    request_verbs = (
        "need",
        "need to",
        "help me",
        "can you",
        "could you",
        "start",
        "run",
        "generate",
        "create",
        "make",
        "write",
        "prepare",
        "begin",
        "请",
        "帮我",
        "想要",
        "想做",
        "写一份",
        "做一份",
        "给我",
        "请求",
        "开始",
        "准备",
    )

    if any(v in lower for v in request_verbs):
        return True

    # Shorthand commands like "company research InWorld AI"
    if re.search(r"\b(?:company\s+research|research\s+report|due\s+diligence|dd\s+report|investment\s+memo)\b\s+(?:on\s+)?(?:for\s+)?[a-z0-9\u4e00-\u9fff]", lower):
        return True
    if re.search(r"\b(?:公司研究|研究报告|尽调|投研)\b[\s:：，。,:;]*(?:一份|一下)?[a-z0-9\u4e00-\u9fff]", lower):
        return True

    return False


def _is_news_summary_intent(text: str) -> bool:
    """True when user is requesting a news summary (not casual mention)."""
    lower = (text or "").lower()
    if not lower:
        return False

    # Keep knowledge style questions in normal chat.
    knowledge_prompts = (
        "what do you know",
        "do you know",
        "can you tell me",
        "你知道",
        "你了解",
        "你能告诉",
        "tell me about",
    )
    if any(p in lower for p in knowledge_prompts):
        return False

    trigger_phrases = (
        "news summary",
        "news smmary",
        "news digest",
        "news roundup",
        "新闻",
        "新闻汇总",
        "新闻摘要",
        "今日新闻",
        "今日要闻",
        "daily news",
        "latest news",
        "major news",
        "重大新闻",
        "最近新闻",
    )
    request_verbs = (
        "summary",
        "summarize",
        "汇总",
        "给我",
        "帮我",
        "请",
        "帮我",
        "帮一下",
        "整理",
        "做一份",
        "帮我做",
        "写一份",
        "today",
        "yesterday",
        "today's",
        "昨日",
        "今天",
    )
    if not any(p in lower for p in trigger_phrases):
        return False
    return any(v in lower for v in request_verbs)


def _extract_news_summary_request(text: str) -> tuple[str, str, str]:
    """Parse timezone/date/topic hints from user text."""
    tz_alias = {
        "beijing": "Asia/Shanghai",
        "北京时间": "Asia/Shanghai",
        "东京": "Asia/Tokyo",
        "日本时间": "Asia/Tokyo",
        "东京时间": "Asia/Tokyo",
        "纽约": "America/New_York",
        "纽约时间": "America/New_York",
        "utc+8": "UTC+8",
        "utc+9": "UTC+9",
        "utc+0": "UTC",
        "utc": "UTC",
        "gmt+8": "UTC+8",
        "gmt+9": "UTC+9",
    }
    raw = (text or "").strip()
    lower = raw.lower()

    tz = "Asia/Shanghai"
    for key, val in tz_alias.items():
        if key in lower:
            tz = val
            break

    # timezone fallback: explicit UTC offset like UTC+8 / GMT+8
    m = re.search(r"\b(?:utc|gmt)\s*([+-]\d{1,2})(?:\s*:\s*(\d{2}))?\b", lower)
    if m:
        tz = f"UTC{m.group(1)}"

    date_token = "yesterday"
    if re.search(r"\b(today|今日|今天|today's)\b", lower):
        date_token = "today"
    elif re.search(r"\b(yesterday|昨[天日]|昨日)\b", lower):
        date_token = "yesterday"
    else:
        explicit = re.search(r"\b(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})", raw)
        if explicit:
            y, mth, day = explicit.groups()
            date_token = f"{int(y):04d}-{int(mth):02d}-{int(day):02d}"
        else:
            explicit_cn = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", raw)
            if explicit_cn:
                a, b, c = explicit_cn.groups()
                if len(c) == 2:
                    now = datetime.now()
                    c = str(now.year // 100 * 100 + int(c))
                date_token = f"{int(c):04d}-{int(a):02d}-{int(b):02d}"

    topic_hits = []
    topic_patterns = (
        ("AI", (r"\bai\b", "artificial intelligence", "machine learning", "llm", "人工智能", "大模型", "机器学习")),
        ("Finance", ("金融", "finance", "financial", "market", "markets", "banking", "银行", "证券", "保险", "财报")),
        ("US-China Relations", ("中美", "中美关系", "u.s. china", "us-china", "trade war", "tariff", "关税", "贸易战", "外交")),
        ("Japan Politics", ("日本政治", "japan politics", "japanese politics", "japan cabinet", "日本", "内阁", "选举")),
    )
    for topic, pats in topic_patterns:
        for pat in pats:
            if pat.startswith(r"\b"):
                if re.search(pat, lower):
                    topic_hits.append(topic)
                    break
            elif pat in lower:
                topic_hits.append(topic)
                break
    topics = ",".join(dict.fromkeys(topic_hits))
    return tz, date_token, topics


def _infer_research_depth(text: str) -> str:
    lower = (text or "").lower()
    if any(k in lower for k in ("investment", "invest", "投委", "投资级")):
        return "investment"
    if any(k in lower for k in ("deep", "深入", "详细", "深度")):
        return "deep"
    if any(k in lower for k in ("brief", "short", "简要", "简单")):
        return "brief"
    return "standard"


def _clean_company_candidate(candidate: str) -> str:
    c = (candidate or "").strip()
    c = c.strip("`'\"“”‘’[]()（）")
    c = re.sub(r"\s+", " ", c).strip()
    c = re.sub(r"^(please|can you|could you|help me|帮我|请|麻烦)\s+", "", c, flags=re.I)
    c = re.sub(r"\b(deep|brief|standard|investment|invest|detailed|short)\b\s*$", "", c, flags=re.I).strip()
    c = re.sub(r"(投资级|深度|深入|简要|详细)\s*$", "", c).strip()
    c = c.strip("`'\"“”‘’[]()（）")
    stopwords = {"做个", "做一份", "一份", "报告", "研究", "公司研究", "研究报告", "尽调", "投研"}
    if c in stopwords:
        return ""
    return c[:80].strip()


def _extract_company_for_research(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""

    explicit = re.search(r"\bcompany\s*=\s*([A-Za-z0-9._&\- ]{1,80})", raw, flags=re.I)
    if explicit:
        return _clean_company_candidate(explicit.group(1))

    patterns = [
        r"(?:company\s+research|research\s+report|due\s+diligence|dd\s+report|investment\s+memo)\s+(?:on|for)\s+([^,.;!?，。！？]+)",
        r"(?:on|for)\s+([^,.;!?，。！？]+)\s+(?:company\s+research|research\s+report|due\s+diligence|dd\s+report)",
        r"(?:公司研究|研究报告|尽调|投研)(?:一下|下)?(?:\s*[:：])?\s*([A-Za-z0-9\u4e00-\u9fff&·()（）\-\s]{2,80})",
        r"([A-Za-z0-9\u4e00-\u9fff&·()（）\-\s]{2,80})\s*(?:公司研究|研究报告|尽调|投研)",
    ]
    for pattern in patterns:
        m = re.search(pattern, raw, flags=re.I)
        if not m:
            continue
        company = _clean_company_candidate(m.group(1))
        if company:
            return company
    return ""


def _extract_company_for_financial_analysis(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""

    explicit = re.search(r"\bcompany\s*=\s*([A-Za-z0-9._&\- ]{1,80})", raw, flags=re.I)
    if explicit:
        return _clean_company_candidate(explicit.group(1))

    patterns = [
        r"(?:financial\s+analysis|public\s+analysis|financial\s+report|fundamental\s+analysis)\s+(?:of|for|on)\s+([^,.;!?，。！？]+)",
        r"(?:of|for|on)\s+([^,.;!?，。！？]+)\s+(?:financial\s+analysis|public\s+analysis|financial\s+report|fundamental\s+analysis)",
        r"(?:财务分析|财务报表|财务指标|公开财报)(?:一下|下)?(?:\s*[:：])?\s*([A-Za-z0-9\u4e00-\u9fff&·()（）\-\s]{2,80})",
        r"([A-Za-z0-9\u4e00-\u9fff&·()（）\-\s]{2,80})\s*(?:财务分析|财务报表|财务指标|公开财报)",
    ]
    for pattern in patterns:
        m = re.search(pattern, raw, flags=re.I)
        if not m:
            continue
        company = _clean_company_candidate(m.group(1))
        if company:
            return company
    return ""


def _is_public_financial_analysis_intent(text: str) -> bool:
    lower = (text or "").lower()
    if not lower:
        return False

    triggers = (
        "financial analysis",
        "public analysis",
        "financial report",
        "fundamental analysis",
        "public financial analysis",
        "财务分析",
        "财务报表",
        "财务指标",
        "公开财报",
    )
    if not any(t in lower for t in triggers):
        return False

    request_verbs = (
        "need",
        "need to",
        "help me",
        "can you",
        "could you",
        "start",
        "run",
        "generate",
        "create",
        "make",
        "write",
        "prepare",
        "begin",
        "请",
        "帮我",
        "做一份",
        "给我",
        "请求",
        "准备",
    )
    if not any(v in lower for v in request_verbs):
        return True
    return True


def _extract_skill_report_and_path(skill_output: str, marker: str) -> tuple[str, str]:
    output = (skill_output or "").strip()
    if not output or not marker:
        return "", ""

    path = ""
    path_m = re.search(
        rf"\[{re.escape(marker)}\]\s*(?:报告已保存至|Saved to)[:：]\s*(.+)",
        output,
        flags=re.I,
    )
    if path_m:
        path = path_m.group(1).strip()

    body_m = re.search(
        rf"\[{re.escape(marker)}\]\s*REPORT_BEGIN\s*(.*?)\s*\[{re.escape(marker)}\]\s*REPORT_END",
        output,
        flags=re.S,
    )
    report = body_m.group(1).strip() if body_m else output
    return report, path


def _extract_report_and_path(skill_output: str) -> tuple[str, str]:
    # Backward compatible helper used by existing company-research flow.
    output = (skill_output or "").strip()
    if not output:
        return "", ""
    return _extract_skill_report_and_path(output, "company_research")


async def _run_company_research_and_send(bot, chat_id: int, character_prompt: str, company: str, depth: str) -> None:
    timeout = int(os.environ.get("SKILL_EXEC_TIMEOUT", "900"))
    output = await asyncio.to_thread(
        _cb.execute_skill_script,
        "Company Research",
        {"company": company, "depth": depth},
        timeout,
    )

    if output.startswith("[Skill exit") or output.startswith("[Skill exec error]"):
        await send_text_chunked(
            bot,
            chat_id,
            "Company report failed. I can retry if you want.\n\n" + output[:2000],
        )
        _append_conversation_log(character_prompt or "", f"[Background company research] {company} ({depth})", output[:2000])
        return

    report, path = _extract_report_and_path(output)
    done_msg = f"Company report is ready for {company} ({depth})."
    if path:
        done_msg += f"\nSaved to: {path}"
    await send_text_chunked(bot, chat_id, done_msg)

    if report:
        # Avoid flooding the chat; keep a sizable preview and rely on saved markdown for full text.
        preview_limit = 12000
        preview = report if len(report) <= preview_limit else (report[:preview_limit] + "\n\n[Truncated in chat. Full report is saved to file.]")
        await send_text_chunked(bot, chat_id, preview)
        _append_conversation_log(character_prompt or "", f"[Background company research] {company} ({depth})", preview[:3000])


async def _run_public_financial_analysis_and_send(
    bot,
    chat_id: int,
    character_prompt: str,
    company: str,
    depth: str,
    request: str,
    output_dir: str | None = None,
) -> None:
    timeout = int(os.environ.get("SKILL_EXEC_TIMEOUT", "900"))
    args = {"company": company, "depth": depth, "request": request}
    if output_dir:
        args["output_dir"] = output_dir
    output = await asyncio.to_thread(
        _cb.execute_skill_script,
        "Public Financial Analysis",
        args,
        timeout,
    )

    if output.startswith("[Skill exit") or output.startswith("[Skill exec error]"):
        await send_text_chunked(
            bot,
            chat_id,
            "Public financial analysis failed. I can retry if you want.\n\n" + output[:2000],
        )
        _append_conversation_log(character_prompt or "", f"[Background public financial analysis] {company} ({depth})", output[:2000])
        return

    report, path = _extract_skill_report_and_path(output, "public_financial_analysis")
    done_msg = f"Public financial analysis is ready for {company} ({depth})."
    if path:
        done_msg += f"\nSaved to: {path}"
    await send_text_chunked(bot, chat_id, done_msg)

    if report:
        preview_limit = 12000
        preview = report if len(report) <= preview_limit else (report[:preview_limit] + "\n\n[Truncated in chat. Full report is saved to file.]")
        await send_text_chunked(bot, chat_id, preview)
        _append_conversation_log(character_prompt or "", f"[Background public financial analysis] {company} ({depth})", preview[:3000])


async def _run_news_summary_and_send(
    bot,
    chat_id: int,
    character_prompt: str,
    timezone_label: str,
    date_token: str,
    topics: str,
    query_text: str,
) -> None:
    timeout = int(os.environ.get("SKILL_EXEC_TIMEOUT", "900"))
    output = await asyncio.to_thread(
        _cb.execute_skill_script,
        "News Summary",
        {"timezone": timezone_label, "date": date_token, "topics": topics, "query": query_text},
        timeout,
    )

    if output.startswith("[Skill exit") or output.startswith("[Skill exec error]"):
        await send_text_chunked(
            bot,
            chat_id,
            "News summary failed. I can retry if you want.\n\n" + output[:2000],
        )
        _append_conversation_log(
            character_prompt or "",
            f"[Background news summary] {date_token} ({timezone_label})",
            output[:2000],
        )
        return

    report, path = _extract_skill_report_and_path(output, "news_summary")
    done_msg = f"News summary is ready for {date_token} ({timezone_label})."
    if path:
        done_msg += f"\nSaved to: {path}"
    await send_text_chunked(bot, chat_id, done_msg)

    if report:
        preview_limit = 12000
        preview = report if len(report) <= preview_limit else (report[:preview_limit] + "\n\n[Truncated in chat. Full report is saved to file.]")
        await send_text_chunked(bot, chat_id, preview)
        _append_conversation_log(character_prompt or "", f"[Background news summary] {date_token} ({timezone_label})", preview[:3000])


def _history_to_entries(history: list) -> list[dict]:
    """Convert [(user, asst), ...] to [{user, assistant}, ...] for run_snap."""
    return [{"user": u, "assistant": a} for u, a in history]


def _run_snap_to_completion(entries: list, character_prompt: str, xai_key: str, last_snap_entry_count: int | None = None):
    """Sync: consume run_snap, return (gallery_list, story, error_msg, new_snap_count). error_msg is None on success; new_snap_count is len(entries) on success for caller to persist."""
    last_status = ""
    for gallery_list, status_msg, _, story in run_snap(
        [], character_prompt, "grok", xai_key, entries=entries, last_snap_entry_count=last_snap_entry_count
    ):
        last_status = status_msg or last_status
        if story and len(gallery_list) >= _dp.SNAP_NUM_IMAGES:
            return (gallery_list, story, None, len(entries))
    return ([], "", last_status or "Snapshot generation failed.", None)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hi! Chat with me (memory & skills enabled), or use /snap to generate a Visual Snapshot from our conversation."
    )


async def on_error(update: Update | None, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log unexpected exceptions so runtime issues are visible in runner.log."""
    chat_id = None
    if update and update.effective_chat:
        chat_id = update.effective_chat.id
    err = context.error
    _log(f"Unhandled handler error (chat={chat_id}): {err!r}")


async def cmd_snap(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    state = get_state(chat_id)

    if not state["history"]:
        await update.message.reply_text("No conversation yet. Chat a few turns first, then try /snap.")
        return

    await update.message.reply_text("Generating snapshot… 生成中，可继续聊天。")

    bot = context.bot
    entries = _history_to_entries(state["history"])
    character_prompt = state["character_prompt"] or ""
    xai_key = os.environ.get("XAI_API_KEY", "").strip()

    async def _do_snap_and_send():
        try:
            gallery_list, story, error_msg, new_snap_count = await asyncio.to_thread(
                _run_snap_to_completion, entries, character_prompt, xai_key, state.get("last_snap_entry_count")
            )
            if error_msg:
                await send_text_chunked(bot, chat_id, error_msg)
            else:
                if new_snap_count is not None:
                    state["last_snap_entry_count"] = new_snap_count
                    _save_states()
                for path, caption in gallery_list:
                    if path and os.path.isfile(path):
                        cap = (caption or "")[:TELEGRAM_MAX_CAPTION_LENGTH]
                        with open(path, "rb") as f:
                            await bot.send_photo(chat_id, photo=f, caption=cap)
                await send_text_chunked(bot, chat_id, story)
        except Exception as e:
            await send_text_chunked(bot, chat_id, f"Snapshot failed: {e!s}")

    asyncio.create_task(_do_snap_and_send())


def _clear_global_memory() -> str:
    """Clear MEMORY.md, memory/*.md, and .memory_index.sqlite. Return '' on success, error message on failure."""
    try:
        workspace_dir = getattr(_cb, "WORKSPACE_DIR", None)
        if workspace_dir is None:
            return ""
        workspace_dir = Path(workspace_dir)
        mem_md = workspace_dir / "MEMORY.md"
        if mem_md.exists():
            mem_md.write_text("", encoding="utf-8")
        memory_dir = workspace_dir / "memory"
        if memory_dir.is_dir():
            for f in memory_dir.glob("*.md"):
                try:
                    f.unlink()
                except Exception:
                    pass
        index_path = Path(getattr(_cb, "MEMORY_INDEX_PATH", "") or (workspace_dir / ".memory_index.sqlite"))
        if index_path.exists():
            index_path.unlink()
        if hasattr(_cb, "_MEMORY_FLUSH_CURSOR_TURNS"):
            _cb._MEMORY_FLUSH_CURSOR_TURNS = 0
        return ""
    except Exception as e:
        return str(e)


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Clear this chat's history and global long-term memory."""
    chat_id = update.effective_chat.id
    _log(f"/clear requested for chat {chat_id}")
    await send_text_chunked(context.bot, chat_id, "正在清空本对话历史与长期记忆，请稍候…")
    state = get_state(chat_id)
    state["history"] = []
    state["character_prompt"] = DEFAULT_PERSONA
    _save_states()

    err = await asyncio.to_thread(_clear_global_memory)
    if err:
        await send_text_chunked(context.bot, chat_id, f"对话历史已清空。长期记忆清除时出错：{err}")
        _log(f"/clear completed with clear failure for chat {chat_id}: {err}")
    else:
        _log(f"/clear completed for chat {chat_id}")
        await send_text_chunked(context.bot, chat_id, "已清空本对话历史与长期记忆。")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    user_msg = (update.message.text or "").strip()
    if not user_msg:
        return

    state = get_state(chat_id)
    await context.bot.send_chat_action(chat_id, "typing")

    use_vector = os.environ.get("MEMORY_SEARCH_ENABLED", "").strip().lower() in ("1", "true", "yes")
    enable_skill_exec = os.environ.get("SKILL_EXEC_ENABLED", "").strip().lower() in ("1", "true", "yes")

    if enable_skill_exec and _is_news_summary_intent(user_msg):
        executable = _cb.get_executable_skills()
        if "News Summary" in executable:
            timezone_label, date_token, topics = _extract_news_summary_request(user_msg)
            ack = (
                "Got it. I started a background news summary job. "
                f"Date target: {date_token}, timezone: {timezone_label}."
            )
            if topics:
                ack += f" Topics: {topics}."
            ack += " You can keep chatting; I will send the report when ready."
            state["history"] = list(state["history"]) + [(user_msg, ack)]
            _append_conversation_log(state["character_prompt"], user_msg, ack)
            _save_states()
            await send_text_chunked(context.bot, chat_id, ack)
            asyncio.create_task(
                _run_news_summary_and_send(
                    context.bot,
                    chat_id,
                    state["character_prompt"] or "",
                    timezone_label,
                    date_token,
                    topics,
                    user_msg,
                )
            )
            return

    if enable_skill_exec and _is_public_financial_analysis_intent(user_msg):
        executable = _cb.get_executable_skills()
        if "Public Financial Analysis" in executable:
            company = _extract_company_for_financial_analysis(user_msg)
            depth = _infer_research_depth(user_msg)
            if not company:
                await send_text_chunked(
                    context.bot,
                    chat_id,
                    "I can run this in background. Please share a public company (ticker or company name).",
                )
                return
            output_dir = "/Users/leiyang/Desktop/Coding/telegramBOT/workspace/bot_2/reports/Financail_analysis"
            ack = (
                f"Got it. I started a background public financial analysis for {company} ({depth}). "
                "You can keep chatting; I will send the report when it is ready."
            )
            state["history"] = list(state["history"]) + [(user_msg, ack)]
            _append_conversation_log(state["character_prompt"], user_msg, ack)
            _save_states()
            await send_text_chunked(context.bot, chat_id, ack)
            asyncio.create_task(
                _run_public_financial_analysis_and_send(
                    context.bot,
                    chat_id,
                    state["character_prompt"] or "",
                    company,
                    depth,
                    (user_msg or "").strip().replace("\n", " "),
                    output_dir,
                )
            )
            return

    if enable_skill_exec and _is_company_research_intent(user_msg):
        executable = _cb.get_executable_skills()
        if "Company Research" in executable:
            company = _extract_company_for_research(user_msg)
            depth = _infer_research_depth(user_msg)
            if not company:
                await send_text_chunked(
                    context.bot,
                    chat_id,
                    "I can run this in background. Please give the company name (and optional depth: brief/standard/deep/investment).",
                )
                return

            ack = (
                f"Got it. I started a background company report for {company} ({depth}). "
                "You can keep chatting; I will send the report when it is ready."
            )
            state["history"] = list(state["history"]) + [(user_msg, ack)]
            _append_conversation_log(state["character_prompt"], user_msg, ack)
            _save_states()
            await send_text_chunked(context.bot, chat_id, ack)
            asyncio.create_task(_run_company_research_and_send(context.bot, chat_id, state["character_prompt"] or "", company, depth))
            return

    full_reply = ""
    history_for_state = list(state["history"])

    for h, _m, _s, wav_path in stream_chat(
        state["character_prompt"],
        state["history"],
        user_msg,
        enable_tts=False,
        tts_api_key="",
        tts_backend="dashscope",
        chat_backend="grok",
        xai_api_key=os.environ.get("XAI_API_KEY", ""),
        use_memory=True,
        use_vector_search=use_vector,
        enable_skill_exec=enable_skill_exec,
    ):
        if h:
            pairs = _history_to_tuples(h)
            if pairs:
                last_user, last_asst = pairs[-1]
                full_reply = last_asst or ""
                history_for_state = [(u, a) for u, a in pairs]

    state["history"] = history_for_state
    _append_conversation_log(state["character_prompt"], user_msg, full_reply)
    _save_states()

    await send_text_chunked(context.bot, chat_id, full_reply)


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env")

    t = threading.Thread(target=_run_config_browser, daemon=True)
    t.start()

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("snap", cmd_snap))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_error_handler(on_error)

    retry_delay = int(os.environ.get("BOT_POLL_RETRY_DELAY_SEC", "5").strip() or 5)
    max_delay = int(os.environ.get("BOT_POLL_RETRY_MAX_DELAY_SEC", "120").strip() or 120)
    max_retries = int(os.environ.get("BOT_POLL_MAX_RETRIES", "0").strip() or 0)

    attempts = 0
    while True:
        try:
            print("[runner] Starting Telegram polling...", flush=True)
            app.run_polling()
            break
        except KeyboardInterrupt:
            raise
        except NetworkError as exc:
            attempts += 1
            if max_retries and attempts >= max_retries:
                print(f"[runner] Exiting after {attempts} Telegram polling failures: {exc}", flush=True)
                raise

            wait_sec = min(max_delay, retry_delay * (2 ** (attempts - 1)))
            print(f"[runner] Telegram network error ({exc}). Retry {attempts}/{max_retries or 'inf'} in {wait_sec}s...", flush=True)
            time.sleep(wait_sec)
            continue


if __name__ == "__main__":
    main()
