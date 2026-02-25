"""
Telegram agent runner — ChatBot_OpenClaw (memory, skills, game guide) + Visual Snapshot (/snap), Grok backend.
Requires: TELEGRAM_BOT_TOKEN, XAI_API_KEY in .env
Optional: TELEGRAM_PERSONA_FILE, CHATBOT_WORKSPACE, SKILL_EXEC_ENABLED, MEMORY_SEARCH_ENABLED, OPENAI_API_KEY
"""

import asyncio
import html as html_module
import json
import atexit
import os
import random
import tempfile
import re
import sys
import threading
import time
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import smtplib
from email.message import EmailMessage

_script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(_script_dir))

import requests
import email.utils
from telegram import InputMediaPhoto, Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from telegram.error import NetworkError

try:
    from dotenv import load_dotenv
except Exception:
    raise SystemExit(
        "Missing dependency: python-dotenv. Install requirements first: pip install -r requirements.txt"
    )

load_dotenv(_script_dir / ".env")


def _normalize_grok_chat_model(model: str | None) -> str:
    """Keep Grok model config aligned with allowed production model."""
    normalized = (model or "").strip()
    if not normalized or normalized in {"grok-4-0709", "grok-4", "grok-4-1-fast-reasoning", "grok-4-1-fast-non-reasoning"}:
        return "grok-4-fast-reasoning"
    return normalized


# Determine bot id first, then load persona.
_workspace_env = (os.environ.get("CHATBOT_WORKSPACE") or "").strip()
if _workspace_env:
    _bot_id = Path(_workspace_env).name
else:
    _bot_id = None

if _bot_id:
    _bot_env_path = _script_dir / f".env.{_bot_id}"
    if _bot_env_path.exists():
        load_dotenv(_bot_env_path)

os.environ["GROK_CHAT_MODEL"] = _normalize_grok_chat_model(os.environ.get("GROK_CHAT_MODEL"))

# Load character persona from TELEGRAM_PERSONA_FILE (path relative to script dir),
# with hard preference for bot_1/bot_3 persona files on disk regardless of env path.
_persona_filename = os.environ.get("TELEGRAM_PERSONA_FILE", "").strip()
_persona_path = None
if _bot_id in {"bot_1", "bot_3"}:
    forced_persona = (_script_dir / "personas" / _bot_id / "persona.txt").resolve()
    if forced_persona.exists():
        _persona_path = forced_persona

if _persona_path is None and _persona_filename:
    _persona_path = (_script_dir / _persona_filename).resolve()
    if not _persona_path.exists():
        _persona_path = (_script_dir / "personas" / _persona_filename).resolve()
if _persona_path and _persona_path.exists():
    try:
        DEFAULT_PERSONA = _persona_path.read_text(encoding="utf-8").strip()
    except Exception:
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

# Scope dynamic-prompt artifacts by bot workspace when available, so /snap artifacts
# (story.md / snap_state.json / design / snapshots) are isolated per bot.
def _configure_bot_scoped_dynamic_prompt_dirs(bot_id: str | None) -> None:
    global CHAT_LOG_DIR
    if bot_id:
        _bot_log_dir_local = _dp.CHAT_LOG_DIR / bot_id
        _dp.CHAT_LOG_DIR = _bot_log_dir_local
        _dp.CONVERSATIONS_LOG = _bot_log_dir_local / "conversations.jsonl"
        _dp.SNAP_LOG_DIR = _bot_log_dir_local / "snaps"
        _dp.SNAP_STATE_FILE = _bot_log_dir_local / "snap_state.json"
        _dp.SNAP_CHARACTER_DESIGN_FILE = _bot_log_dir_local / "snap_character_design.txt"
    _bot_log_dir_local = _dp.CHAT_LOG_DIR
    _bot_log_dir_local.mkdir(parents=True, exist_ok=True)
    _dp.CHAT_LOG_DIR = _bot_log_dir_local
    CHAT_LOG_DIR = _dp.CHAT_LOG_DIR


# Per-bot state file so each bot has its own chat state (fixes shared Ani persona when switching bots)
if _workspace_env:
    _bot_id = Path(_workspace_env).name
else:
    _bot_id = None

_configure_bot_scoped_dynamic_prompt_dirs(_bot_id)
if _bot_id:
    TELEGRAM_STATES_FILE = CHAT_LOG_DIR / "qx_states.json"
    TELEGRAM_STATES_FILE.parent.mkdir(parents=True, exist_ok=True)
else:
    TELEGRAM_STATES_FILE = CHAT_LOG_DIR / "qx_states.json"

IS_BOT3 = _bot_id == "bot_3" if _workspace_env else False
IS_BOT4 = _bot_id == "thought_keeper_bot" if _workspace_env else False
IS_BOT_STORY_ENABLED = _bot_id in {"bot_1", "bot_3"} if _workspace_env else False
BOT4_PENDING_MODE = "awaiting_confirmation"
BOT1_PROACTIVE_ENABLED = (
    os.environ.get("BOT1_PROACTIVE_ENABLED", os.environ.get("BOT3_PROACTIVE_ENABLED", "1"))
    .strip().lower()
    in ("1", "true", "yes")
)
BOT3_PROACTIVE_ENABLED = os.environ.get("BOT3_PROACTIVE_ENABLED", "1").strip().lower() in ("1", "true", "yes")
BOT1_PROGRESS_HEADER_ENABLED = (
    os.environ.get("BOT1_PROGRESS_HEADER", os.environ.get("BOT3_PROGRESS_HEADER", "0"))
    .strip().lower()
    in ("1", "true", "yes", "on")
)
BOT3_PROGRESS_HEADER_ENABLED = os.environ.get("BOT3_PROGRESS_HEADER", "0").strip().lower() in ("1", "true", "yes", "on")
_STORY_PROACTIVE_ENABLED = BOT1_PROACTIVE_ENABLED if _bot_id == "bot_1" else BOT3_PROACTIVE_ENABLED
_STORY_PROGRESS_HEADER_ENABLED = (
    BOT1_PROGRESS_HEADER_ENABLED if _bot_id == "bot_1" else BOT3_PROGRESS_HEADER_ENABLED
)
_STORY_LLM_SCENE_RECONCILE = (
    os.environ.get(
        "STORY_LLM_SCENE_RECONCILE",
        "1" if _bot_id == "bot_3" else "0",
    ).strip().lower()
    in ("1", "true", "yes", "on")
)
_FORCE_TWO_PERSON_ZERO = os.environ.get("FORCE_TWO_PERSON_ZERO", "0").strip().lower() in ("1", "true", "yes", "on")
REPORT_EXPORT_MASTER_ENABLED = os.environ.get("REPORT_EXPORT_GIT_ENABLED", None)
_bot4_state_locks: dict[int, asyncio.Lock] = {}


def _is_truthy_env(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def force_two_person_zero(enabled: bool = True) -> None:
    """Force two-person detection to always return 0 for now-image generation."""
    global _FORCE_TWO_PERSON_ZERO
    _FORCE_TWO_PERSON_ZERO = bool(enabled)


def is_two_person_zero_forced() -> bool:
    """Return whether two-person detection is currently forced off."""
    return bool(_FORCE_TWO_PERSON_ZERO)


def _report_export_enabled() -> bool:
    if REPORT_EXPORT_MASTER_ENABLED is not None:
        return _is_truthy_env(REPORT_EXPORT_MASTER_ENABLED)
    return _is_truthy_env(os.environ.get("REPORT_EXPORT_ENABLED", "0"))


def _report_export_target() -> str:
    return (os.environ.get("REPORT_EXPORT_TARGET", "s3")).strip().lower()


def _slugify_export_segment(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]", "-", (value or "").strip())
    slug = re.sub(r"-{2,}", "-", slug).strip("-.")
    return slug or "default"

def _safe_int(value: str | None, default: int) -> int:
    try:
        return int((value or "").strip())
    except Exception:
        return default


def _is_time_like(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", value or "")
    if not m:
        return None
    hh = _safe_int(m.group(1), 0)
    mm = _safe_int(m.group(2), 0)
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return hh, mm


def _email_send_enabled() -> bool:
    return _is_truthy_env(os.environ.get("REPORT_EMAIL_ENABLED", "0"))


def _email_targets() -> str:
    return (os.environ.get("REPORT_EMAIL_TO") or "lei.yang.2003@gmail.com").strip()


def _ensure_markdown_report_path(saved_path: str, report_body: str = "") -> str:
    if not saved_path or not os.path.isfile(saved_path):
        return ""
    candidate = Path(saved_path)
    if candidate.suffix.lower() == ".md":
        return str(candidate)

    content = report_body.strip()
    if not content:
        try:
            content = candidate.read_text(encoding="utf-8")
        except Exception:
            content = ""

    if not content:
        return str(candidate)

    try:
        md_candidate = candidate.with_suffix(".md")
    except Exception:
        md_candidate = candidate.with_name(f"{candidate.name}.md")

    try:
        md_candidate.write_text(content, encoding="utf-8")
        return str(md_candidate)
    except Exception:
        _log(f"Failed to create markdown email attachment for {candidate}; sending original file.")
        return str(candidate)


def _is_bot2_email_enabled() -> bool:
    if _bot_id != "research_bot":
        return False
    return _is_truthy_env(os.environ.get("BOT2_REPORT_EMAIL_ENABLED", os.environ.get("REPORT_EMAIL_ENABLED", "0")))


def _is_bot4_daily_email_enabled() -> bool:
    if _bot_id != "thought_keeper_bot":
        return False
    return _is_truthy_env(os.environ.get("BOT4_DAILY_MEMORY_EMAIL_ENABLED", os.environ.get("REPORT_EMAIL_ENABLED", "0")))


def _bot4_daily_schedule() -> tuple[int, int]:
    return _is_time_like(os.environ.get("BOT4_DAILY_MEMORY_EMAIL_TIME", "23:00")) or (23, 0)


def _next_run_delay_seconds():
    hh, mm = _bot4_daily_schedule()
    now = datetime.now()
    next_run = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if next_run <= now:
        next_run = next_run + timedelta(days=1)
    return max(1, int((next_run - now).total_seconds()))


def _build_report_email(subject: str, saved_path: str, recipient: str, extra_body: str = "") -> EmailMessage | None:
    if not recipient or not saved_path or not os.path.isfile(saved_path):
        return None
    smtp_host = (os.environ.get("REPORT_EMAIL_SMTP_HOST") or "").strip()
    smtp_port = _safe_int(os.environ.get("REPORT_EMAIL_SMTP_PORT"), 587)
    smtp_user = (os.environ.get("REPORT_EMAIL_SMTP_USER") or "").strip()
    smtp_pass = (os.environ.get("REPORT_EMAIL_SMTP_PASSWORD") or "").strip()
    sender = (os.environ.get("REPORT_EMAIL_FROM") or smtp_user or recipient).strip()

    if not smtp_host or not smtp_user or not smtp_pass:
        _log("Email environment incomplete: REPORT_EMAIL_SMTP_HOST/USER/PASSWORD required.")
        return None

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg["Date"] = email.utils.formatdate(localtime=True)
    body = extra_body or f"Report file attached: {os.path.basename(saved_path)}"
    msg.set_content(body)
    try:
        content = Path(saved_path).read_text(encoding="utf-8")
    except Exception:
        content = ""
    msg.add_attachment(content, filename=os.path.basename(saved_path), subtype="markdown", maintype="text")
    msg["X-Priority"] = "3"

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as s:
            s.starttls()
            s.login(smtp_user, smtp_pass)
            s.send_message(msg)
        return msg
    except Exception as exc:
        _log(f"Failed sending email to {recipient}: {exc}")
        return None


def _report_email_send(saved_path: str, subject_suffix: str, *, report_body: str = "") -> bool:
    if not _email_send_enabled() or not _is_bot2_email_enabled():
        return False
    recipient = _email_targets()
    if not recipient:
        return False

    email_path = _ensure_markdown_report_path(saved_path, report_body)
    if not email_path:
        return False

    report_name = os.path.basename(email_path or "")
    subject = f"Telegram research_bot report: {subject_suffix} - {report_name}"
    msg = _build_report_email(subject, email_path, recipient, extra_body=report_body)
    return bool(msg)


def _collect_memory_summary_text() -> str:
    workspace = getattr(_cb, "WORKSPACE_DIR", None)
    if not workspace:
        return ""
    workspace_dir = Path(workspace)
    memory_md = workspace_dir / "MEMORY.md"
    memory_dir = workspace_dir / "memory"
    segments = []
    date_tag = datetime.now().strftime("%Y-%m-%d")
    segments.append(f"# Memory Summary ({date_tag})")

    if memory_md.exists():
        try:
            whole = memory_md.read_text(encoding="utf-8")
            if whole.strip():
                segments.append("## MEMORY.md")
                segments.append(whole.strip())
        except Exception:
            segments.append("## MEMORY.md\n读取失败")
    else:
        segments.append("## MEMORY.md\n文件不存在")

    if memory_dir.is_dir():
        segments.append("## Daily Memory Notes")
        for p in sorted(memory_dir.glob("*.md"), reverse=True)[:7]:
            segments.append(f"### {p.name}")
            try:
                txt = p.read_text(encoding="utf-8").strip()
                if txt:
                    segments.append(txt)
            except Exception:
                segments.append("读取失败")
    else:
        segments.append("## Daily Memory Notes\n文件夹不存在")

    content = "\n\n".join(segments).strip()
    if len(content) <= 22000:
        return content
    return content[-22000:]


def _write_memory_summary_file() -> str:
    content = _collect_memory_summary_text()
    if not content:
        return ""
    workspace = getattr(_cb, "WORKSPACE_DIR", None)
    if workspace:
        out_dir = Path(workspace) / "reports" / "bot4_memory"
    else:
        out_dir = _script_dir / "reports" / "bot4_memory"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"bot4_memory_summary_{datetime.now().strftime('%Y%m%d')}.md"
    out_file.write_text(content, encoding="utf-8")
    return str(out_file)


def _send_bot4_memory_summary_email() -> str:
    if not _is_bot4_daily_email_enabled():
        return ""
    summary = _write_memory_summary_file()
    if not summary:
        return "No memory content found"
    recipient = _email_targets()
    if not recipient:
        return "No recipient configured"
    msg = _build_report_email("Telegram thought_keeper_bot memory summary", summary, recipient, extra_body="Attached daily memory summary.")
    if not msg:
        return "Email send failed"
    return ""


_bot4_memory_scheduler_started = False


def _run_bot4_memory_email_worker() -> None:
    while True:
        try:
            delay = _next_run_delay_seconds()
            if delay > 0:
                time.sleep(delay)
            if _is_bot4_daily_email_enabled():
                err = _send_bot4_memory_summary_email()
                if err:
                    _log(f"Bot4 memory summary email issue: {err}")
            else:
                _log("Bot4 daily memory email disabled; skipping.")
        except Exception as e:
            _log(f"Bot4 memory scheduler error: {e}")
            time.sleep(300)


def _start_bot4_memory_email_scheduler() -> None:
    global _bot4_memory_scheduler_started
    if _bot4_memory_scheduler_started:
        return
    if not _is_bot4_daily_email_enabled():
        return
    _bot4_memory_scheduler_started = True
    threading.Thread(target=_run_bot4_memory_email_worker, daemon=True).start()
BOT1_SCENES = {
    "main_hall": {
        "title": "大院正厅",
        "summary": "烛光摇晃，檀木屏风映着锦绣屏帘，乔府下人的脚步声在回廊里渐远。",
        "exits": ["courtyard", "study", "opera_room", "guest_room"],
        "hooks": ["老爷即将回到厅内", "侍妾传来茶香与新换的绣鞋请求"],
    },
    "study": {
        "title": "静书楼",
        "summary": "一盏梅花白灯下，琴谱与经卷并列，窗外传来雨声与虫鸣。",
        "exits": ["main_hall", "back_hall"],
        "hooks": ["墨香未散却被你一声轻叩打断", "窗边压着一封未署名的书信"],
    },
    "courtyard": {
        "title": "后院庭院",
        "summary": "石板月影斑驳，桂花香与池水气息混在一起，凉风把绣帘轻轻掀起。",
        "exits": ["main_hall", "garden_pavilion", "tea_house"],
        "hooks": ["远处传来伞铃，梅香更浓了", "池边出现一只悄悄靠近的身影"],
    },
    "guest_room": {
        "title": "闺阁客房",
        "summary": "绣帷半掩，床榻上压着薄软香被，镜前的妆台还留着未干的胭脂。",
        "exits": ["main_hall", "study"],
        "hooks": ["你刚走后，她还在镜前整理衣袖", "夜深，屋外有人轻敲了三下厢门"],
    },
    "garden_pavilion": {
        "title": "月廊凉亭",
        "summary": "桂树下的月廊安静，檀木长凳凉意未退，适合低声私语。",
        "exits": ["courtyard", "main_hall"],
        "hooks": ["风停了片刻，只有灯心在跳", "远处传来一段未完的咏叹"],
    },
    "opera_room": {
        "title": "小戏台",
        "summary": "梨花木桌上摆着折扇与杯盏，旧锣鼓点从楼下缓缓传来。",
        "exits": ["main_hall", "tea_house"],
        "hooks": ["锣鼓刚停，曲牌还没散尽", "她递来一杯温酒，你闻到桂花酒香"],
    },
    "tea_house": {
        "title": "内府茶会",
        "summary": "碧螺春与甜酥点心摆在几案，女仆轻声退场，留下一段可以继续的余温。",
        "exits": ["courtyard", "main_hall", "opera_room"],
        "hooks": ["你们说到往事，茶烟又起了一层薄雾", "她忽然停住语气，手指挑起唇边一缕发丝"],
    },
    "back_hall": {
        "title": "偏殿走廊",
        "summary": "走廊昏黄，红木柱上有旧漆剥落，仆从脚步声近又远。",
        "exits": ["study", "guest_room"],
        "hooks": ["前方出现一张纸鸢灯笼", "她在栏杆上停了一下，低头回望你"],
    },
}

BOT3_SCENES_FALLBACK = {
    "street": {
        "title": "街道",
        "summary": "夜晚街道有些安静，路灯下能听见远处车声。",
        "exits": ["home", "cafe", "park"],
        "hooks": ["天气开始转凉", "附近便利店快关门"],
    },
    "home": {
        "title": "家里",
        "summary": "客厅灯是暖色的，沙发和餐桌都很整洁，适合慢下来聊天。",
        "exits": ["street", "office"],
        "hooks": ["冰箱里还有食材", "阳台上能看到城市夜景"],
    },
    "office": {
        "title": "办公室",
        "summary": "玻璃幕墙外是夜色和城市灯火，办公桌上留着文件和一杯未动的咖啡。",
        "exits": ["home", "street", "cafe", "spa", "restaurant"],
        "hooks": ["你们的交谈变得更专注", "文件夹里有几份未签署的资料需要处理"],
    },
    "cafe": {
        "title": "咖啡店",
        "summary": "店内放着轻音乐，人不多，适合交换近况。",
        "exits": ["street", "park"],
        "hooks": ["店员刚端来热饮", "窗外开始下小雨"],
    },
    "park": {
        "title": "公园",
        "summary": "夜风有点凉，树影在路灯下晃动。",
        "exits": ["street", "cafe"],
        "hooks": ["远处有人在遛狗", "长椅上适合坐下来谈心"],
    },
    "spa": {
        "title": "美容院",
        "summary": "白色瓷砖与温暖雾气交织，护肤香气和柔和灯光把空间包住。",
        "exits": ["home", "office", "street", "restaurant"],
        "hooks": ["蒸汽从玻璃上慢慢化开", "美容液的香气让心情放松了一点"],
    },
    "restaurant": {
        "title": "餐厅",
        "summary": "餐桌上摆着餐具与酒杯，酱香与烤香气混在细碎的爵士里。",
        "exits": ["office", "street", "cafe", "spa", "club"],
        "hooks": ["服务员刚送来热汤", "酒杯碰杯的清脆声停了又起"],
    },
    "club": {
        "title": "银座俱乐部",
        "summary": "吧台边灯光柔亮，低音和掌声像潮水，一秒都带着一点暗涌。",
        "exits": ["home", "street", "restaurant", "office"],
        "hooks": ["灯光变暗，谈话声都变得更细碎", "吧台乐队刚换了一个慢节奏"],
    },
}

BOT1_MOVE_KEYWORDS = {
    "main_hall": ["正厅", "回到正厅", "回乔府", "去大院", "回正屋"],
    "study": ["去书房", "去静书楼", "看书房", "去内书房"],
    "courtyard": ["去后院", "去庭院", "回院子", "去后花园"],
    "guest_room": ["去闺阁", "去客房", "回客房", "去房里", "休息"],
    "garden_pavilion": ["去凉亭", "去月廊", "去那座亭子", "去院子廊子"],
    "opera_room": ["去小戏台", "去戏台", "去表演", "听戏"],
    "tea_house": ["去茶会", "去茶馆", "去内府", "来一壶茶"],
    "back_hall": ["去偏殿", "走廊", "去走廊", "来会客", "去偏厅"],
}

BOT3_MOVE_KEYWORDS_FALLBACK = {
    "home": ["回家", "回去", "回到家", "去家里", "回我们家"],
    "office": ["去办公室", "去Mori Tower", "去顶层办公室", "去你办公室", "去办公室吧"],
    "cafe": ["去咖啡店", "喝咖啡", "去店里", "找个店坐坐"],
    "park": ["去公园", "散步", "走走", "吹吹风"],
    "spa": ["去美容院", "去做美容", "去美容", "去美疗"],
    "restaurant": ["去餐厅", "去意大利餐厅", "去Mirachi", "今晚去吃饭", "去晚餐", "去吃一顿"],
    "club": ["去银座俱乐部", "去club", "去银座Club", "去夜店", "去俱乐部", "去Club"],
    "street": ["出门", "上街", "回到街上"],
}

BOT3_SCENES = BOT1_SCENES if _bot_id == "bot_1" else BOT3_SCENES_FALLBACK
BOT3_MOVE_KEYWORDS = BOT1_MOVE_KEYWORDS if _bot_id == "bot_1" else BOT3_MOVE_KEYWORDS_FALLBACK

_SCENE_KEYWORDS: dict[str, list[str]] = {
    "main_hall": [
        "正厅",
        "主厅",
        "正院大厅",
        "正院大堂",
        "正院",
        "乔府",
        "大院",
        "前厅",
        "偏厅",
        "会客厅",
        "客厅",
        "偏殿",
        "偏堂",
        "主府",
    ],
    "study": [
        "书房",
        "静书阁",
        "静书楼",
        "内书房",
        "书楼",
        "书室",
    ],
    "courtyard": [
        "后院",
        "庭院",
        "院子",
        "后花园",
        "中庭",
        "花园",
    ],
    "guest_room": [
        "秋夜院卧室",
        "秋夜院/卧室",
        "卧室",
        "寝室",
        "闺阁",
        "客房",
        "房间",
        "卧房",
    ],
    "garden_pavilion": [
        "凉亭",
        "月廊",
        "廊子",
        "廊院",
        "花廊",
    ],
    "opera_room": [
        "小戏台",
        "戏台",
        "舞台",
    ],
    "tea_house": [
        "茶室",
        "茶会",
        "茶馆",
        "内府",
    ],
    "back_hall": [
        "走廊",
        "回廊",
        "偏殿",
        "偏楼",
        "廊道",
    ],
    "home": [
        "家里",
        "家中",
        "住所",
        "Roppongi Hills公寓",
        "Roppongi Hills 公寓",
        "Roppongi",
        "RoppongiHills",
        "六本木",
        "六本木公寓",
    ],
    "office": [
        "办公室",
        "Mori Tower",
        "MoriTower",
        "Mori Tower顶层办公室",
        "MoriTower顶层办公室",
        "顶层办公室",
        "你的办公室",
        "你的办公室在Mori Tower",
    ],
    "spa": [
        "美容院",
        "spa",
        "SPA",
        "美疗中心",
        "做美容",
        "美容",
    ],
    "restaurant": [
        "餐厅",
        "餐馆",
        "意大利餐厅",
        "Mirachi",
        "晚餐",
        "晚饭",
        "吃饭",
    ],
    "club": [
        "银座俱乐部",
        "银座Club",
        "club",
        "Club",
        "夜总会",
        "俱乐部",
    ],
    "cafe": [
        "咖啡馆",
        "咖啡厅",
        "咖啡店",
        "店里",
    ],
    "park": [
        "公园",
        "公园里",
    ],
    "street": [
        "街道",
        "街上",
        "路上",
    ],
}


def _extract_section_block(text: str, section_title: str) -> str:
    """Extract the block under a fullwidth-header section marker."""
    text = (text or "").strip()
    if not text:
        return ""
    pattern = rf"(?:【)?{re.escape(section_title)}(?:】)?[\s:：]*\n(.*?)(?=\n\s*【|\Z)"
    m = re.search(pattern, text, re.DOTALL)
    return m.group(1).strip() if m else ""


def _extract_scene_id_from_text(text: str) -> str:
    """Infer a scene id from the most specific location mention in text."""
    raw = (text or "").strip()
    if not raw:
        return ""

    for scene_id, aliases in _SCENE_KEYWORDS.items():
        for alias in aliases:
            if not alias:
                continue
            context_patterns = [
                rf"(?:去|到|回到|回去|回|前往|来到|来|进|到达|抵达|在)\s*{re.escape(alias)}",
                rf"{re.escape(alias)}[里中前后]?(?:见到|见|看到|里|边|中|前|后)",
                rf"^{re.escape(alias)}$",
                rf"{re.escape(alias)}(?:里|中|前|后)?(?=$|[，。;；:：、,\n\t\r ])",
                rf"{re.escape(alias)}(?:的|里|中|前|后|边|旁|旁边|内部)?(?=$|[，。;；:：、,\n\t\r ])",
            ]
            for pattern in context_patterns:
                if re.search(pattern, raw):
                    return scene_id
            if re.search(rf"(?:在|到|回到|回去|去|来|进入|来到|回|进)\s*{re.escape(alias)}(?:的|里|中|前|后)?(?=$|[，。;；:：、,\n\t\r ])", raw):
                return scene_id

    return ""


def _story_scene_candidate_titles() -> list[str]:
    titles: list[str] = []
    for scene_id in BOT3_SCENES:
        title = (BOT3_SCENES[scene_id].get("title") or "").strip()
        if title:
            titles.append(title)
    # Keep frequently used direct aliases from user prompts and persona discussions.
    titles.extend(["书房", "正院大厅", "秋夜院卧室", "秋夜院/卧室", "大院正厅", "静书阁", "静书楼"])
    seen: set[str] = set()
    out: list[str] = []
    for item in titles:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _normalize_scene_text_to_id(text: str) -> str:
    """Map free text scene answer to a valid BOT3 scene id."""
    raw = (text or "").strip()
    if not raw:
        return ""

    for sid, scene in BOT3_SCENES.items():
        title = (scene.get("title") or "").strip()
        if raw == sid or raw == title:
            return sid

    # Remove explicit prefixes that may appear from parser.
    cleaned = re.sub(r"^\s*[【\[]?(?:目前场景|当前场景)(?:：|:)?\s*", "", raw)
    cleaned = re.sub(r"^\s*新场景(?:：|:)?\s*", "", cleaned)
    cleaned = cleaned.replace("】", "").replace("】", "").strip("。；;:： ")

    for part in re.split(r"[，,。.;；\n\r/]", cleaned):
        p = part.strip()
        if not p:
            continue
        for sid, scene in BOT3_SCENES.items():
            title = (scene.get("title") or "").strip()
            if p == sid or p == title:
                return sid

    # Fallback to keyword matching if model returns a phrase with a location mention.
    if "正院" in raw and "厅" in raw:
        return "main_hall"
    if "秋夜院" in raw and ("卧室" in raw or "房" in raw):
        return "guest_room"
    keyword_scene = _extract_scene_id_from_text(cleaned)
    if keyword_scene:
        return keyword_scene
    for kw in _SCENE_KEYWORDS.values():
        for alias in kw:
            if alias in raw:
                return _extract_scene_id_from_text(alias) or ""
    return ""


def _detect_scene_intent_from_keywords(user_text: str, move_keywords: dict[str, list[str]]) -> str | None:
    text = (user_text or "").strip().lower()
    if not text:
        return None
    for scene_id, keywords in (move_keywords or {}).items():
        for keyword in keywords or []:
            if not keyword:
                continue
            if keyword.lower() in text:
                return scene_id
    return None


def _build_scene_turn_actions(
    story_state: dict,
    user_text: str,
    scenes: dict[str, dict],
    move_keywords: dict[str, list[str]],
    *,
    llm_fallback: bool = False,
    history: list[tuple[str, str]] | None = None,
    xai_api_key: str = "",
) -> list[dict]:
    actions: list[dict] = []
    if not isinstance(story_state, dict):
        return actions

    current_scene = _normalize_story_scene(story_state.get("current_scene"))
    candidate = _detect_scene_intent_from_keywords(user_text, move_keywords)
    if not candidate:
        candidate = _normalize_scene_text_to_id(user_text)
    if candidate and candidate in scenes and candidate != current_scene:
        actions.append(
            {"type": "MOVE_SCENE", "target_scene": candidate, "reason": "用户表达了场景切换意图"}
        )
        return actions

    if not llm_fallback:
        return actions

    if not isinstance(history, list):
        history = [(user_text, "")]
    resolved = _infer_scene_from_history(history, xai_key=xai_api_key, fallback_scene_id=current_scene)
    resolved = _normalize_scene_text_to_id(resolved)
    if resolved and resolved in scenes and resolved != current_scene:
        actions.append(
            {"type": "MOVE_SCENE", "target_scene": resolved, "reason": "LLM 场景归一推断"}
        )
    return actions


def _infer_scene_from_history(history: list[tuple[str, str]], xai_key: str = "", fallback_scene_id: str = "") -> str:
    """Infer current scene from history using LLM and return scene id."""
    xai_key = (xai_key or "").strip() or (os.environ.get("XAI_API_KEY") or "").strip()
    if not xai_key:
        return _normalize_story_scene(fallback_scene_id)

    scene_lines = []
    for idx, entry in enumerate(history[-6:], 1):
        u, a = _entry_to_pair(entry)
        scene_lines.append(f"第{idx}轮用户: {u or ''}")
        scene_lines.append(f"第{idx}轮角色: {a or ''}")
        scene_lines.append("")
    scene_text = "\n".join(scene_lines).strip()
    if not scene_text:
        return _normalize_story_scene(fallback_scene_id)

    candidates = "；".join(_story_scene_candidate_titles()) or "未知场景"
    system_prompt = (
        "你是游戏场景识别助手。只从给定候选场景中选择一个最匹配当前状态的场景。\n"
        "只输出最终场景名，不要解释，不要附加任何其它文字。"
    )
    user_prompt = (
        f"候选场景：{candidates}\n\n"
        "根据最近对话判断目前人物所在的具体场所（室内外位置），并输出场景名。\n\n"
        f"{scene_text}"
    )
    scene, err, _meta = _dp._chat_with_fallback_with_meta(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "grok",
        xai_key,
        max_tokens=120,
        temperature=0.1,
        timeout=45,
    )
    if err:
        return _normalize_story_scene(fallback_scene_id)
    scene = (scene or "").strip()
    if not scene:
        return _normalize_story_scene(fallback_scene_id)
    return _normalize_scene_text_to_id(scene) or _normalize_story_scene(fallback_scene_id)


def _extract_initial_scene() -> str:
    initial_section = _extract_section_block(DEFAULT_PERSONA, "初始场景")
    if not initial_section:
        return ""
    cleaned_initial = re.sub(r"[（(][^）)]*[）)]", "", initial_section).strip()
    scene_id = _extract_scene_id_from_text(cleaned_initial)
    if scene_id:
        return scene_id
    scene_id = _normalize_scene_text_to_id(cleaned_initial)
    if scene_id:
        return scene_id
    return ""


_PERSONA_INITIAL_SCENE = _extract_initial_scene()


def _default_story_state() -> dict:
    default_scene = _get_default_story_scene()
    return {
        "current_scene": default_scene,
        "plot_stage": 0,
        "turn_count": 0,
        "recent_events": [],
    }


def _get_default_story_scene() -> str:
    if _bot_id == "bot_3":
        fallback = "home"
    else:
        fallback = "main_hall" if _bot_id == "bot_1" else "street"
    return _normalize_story_scene(_PERSONA_INITIAL_SCENE or fallback)


def _default_story_fallback_scene() -> str:
    if _bot_id == "bot_3":
        return "home"
    return "main_hall" if _bot_id == "bot_1" else "street"


def _story_state_scene_title(story_state: dict | None) -> str:
    if not isinstance(story_state, dict):
        return ""
    scene_id = _normalize_story_scene(story_state.get("current_scene"))
    return BOT3_SCENES.get(scene_id, {}).get("title", "")


def _update_story_scene_from_text(story_state: dict, user_msg: str, assistant_reply: str) -> None:
    if not isinstance(story_state, dict):
        return
    # 仅基于助手回复文本做场景推断（不再混入用户输入），若解析不出则保持场景不变。
    raw_reply = (assistant_reply or "").strip()
    if not raw_reply:
        return
    actions = _build_scene_turn_actions(
        story_state=story_state,
        user_text=raw_reply,
        scenes=BOT3_SCENES,
        move_keywords=BOT3_MOVE_KEYWORDS,
        llm_fallback=False,
        history=[("", raw_reply)],
        xai_api_key=os.environ.get("XAI_API_KEY", ""),
    )
    if not actions and _STORY_LLM_SCENE_RECONCILE:
        reply_without_prefix = _strip_leading_scene_track_prefix(raw_reply)
        actions = _build_scene_turn_actions(
            story_state=story_state,
            user_text=reply_without_prefix,
            scenes=BOT3_SCENES,
            move_keywords=BOT3_MOVE_KEYWORDS,
            llm_fallback=True,
            history=[("", reply_without_prefix)],
            xai_api_key=os.environ.get("XAI_API_KEY", ""),
        )
    if actions:
        print(
            f"[runner] post-turn scene reconcile actions: {[a for a in actions]}",
            flush=True,
        )
    _scene_execute_actions(story_state, actions)


def _append_scene_track_prefix(story_state: dict | None, text: str) -> str:
    tracked_scene = _story_state_scene_title(story_state).strip() or "未知场景"
    scene_track_prefix = f"【场景跟踪】当前场景-{tracked_scene}"
    if text:
        return f"{scene_track_prefix}\n\n{text}"
    return scene_track_prefix


def _remove_scene_track_lines(text: str) -> str:
    """Remove duplicated scene tracking lines that LLM may include in replies."""
    if not isinstance(text, str):
        return ""
    cleaned_lines = []
    for line in text.splitlines():
        line = re.sub(
            r"^\s*【场景跟踪】(?:当前场景|目前场景)-[^\n\r]*",
            "",
            line,
            count=1,
        ).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _strip_leading_scene_track_prefix(text: str) -> str:
    """Remove only the first scene tracking line from assistant text, if present."""
    if not isinstance(text, str):
        return ""
    raw = text.strip()
    if not raw:
        return ""
    lines = raw.splitlines()
    if not lines:
        return raw
    first = lines[0].strip()
    if re.search(r"^\s*【场景跟踪】(?:当前场景|目前场景)-", first):
        return "\n".join(line for line in lines[1:] if line.strip()).strip()
    return raw


def _normalize_story_scene(scene_id: object) -> str:
    scene = (scene_id or "").strip() if isinstance(scene_id, str) else _default_story_fallback_scene()
    return scene if scene in BOT3_SCENES else _default_story_fallback_scene()


def _sanitize_story_state(raw: object) -> dict:
    if not isinstance(raw, dict):
        return _default_story_state()
    state = _default_story_state()
    state["current_scene"] = _normalize_story_scene(raw.get("current_scene"))
    plot_stage = raw.get("plot_stage")
    if isinstance(plot_stage, int) and plot_stage >= 0:
        state["plot_stage"] = plot_stage
    turn_count = raw.get("turn_count")
    if isinstance(turn_count, int) and turn_count >= 0:
        state["turn_count"] = turn_count
    recent_events = raw.get("recent_events")
    if isinstance(recent_events, list):
        clean_events = [str(x) for x in recent_events[-8:]]
        state["recent_events"] = clean_events
    return state


def _scene_execute_actions(story_state: dict, actions: list[dict]) -> list[str]:
    notes: list[str] = []
    for action in actions:
        action_type = action.get("type")
        if action_type == "MOVE_SCENE":
            target = action.get("target_scene")
            current = _normalize_story_scene(story_state.get("current_scene"))
            if target not in BOT3_SCENES:
                continue
            if target != current and target not in BOT3_SCENES[current]["exits"]:
                notes.append(f"现在没法从{BOT3_SCENES[current]['title']}直接去{BOT3_SCENES[target]['title']}，先换条路。")
                continue
            story_state["current_scene"] = target
            summary = BOT3_SCENES[target]["summary"]
            note = f"好，我们去{BOT3_SCENES[target]['title']}。{summary}"
            notes.append(note)
            story_state["recent_events"].append(f"场景切换到{BOT3_SCENES[target]['title']}")
            story_state["recent_events"] = story_state["recent_events"][-8:]
            continue

        if action_type == "ADVANCE_PLOT":
            scene_id = _normalize_story_scene(story_state.get("current_scene"))
            hooks = BOT3_SCENES[scene_id].get("hooks") or []
            hook = action.get("hook")
            if not hook:
                stage = int(story_state.get("plot_stage", 0))
                hook = hooks[stage % len(hooks)] if hooks else "周围环境悄悄发生了变化"
            story_state["plot_stage"] = int(story_state.get("plot_stage", 0)) + 1
            notes.append(f"我想把剧情往前推一点：{hook}。")
            story_state["recent_events"].append(f"主动推进：{hook}")
            story_state["recent_events"] = story_state["recent_events"][-8:]
    return notes


def _scene_runtime_prompt(story_state: dict) -> str:
    scene_id = _normalize_story_scene(story_state.get("current_scene"))
    scene = BOT3_SCENES[scene_id]
    recent = story_state.get("recent_events", [])[-5:]
    recent_text = "\n".join(f"- {x}" for x in recent) if recent else "- 暂无"
    exits = ", ".join(scene.get("exits", []))
    return (
        "[BOT3_SCENE_RUNTIME]\n"
        f"current_scene: {scene_id} ({scene['title']})\n"
        f"scene_summary: {scene['summary']}\n"
        f"reachable_scenes: {exits}\n"
        "recent_story_events:\n"
        f"{recent_text}\n"
        "Instruction: Keep continuity with current scene. Do not proactively advance scene without explicit user request. "
        "When user asks to move scene, follow it smoothly."
    )


def _scene_progress_header(actions: list[dict], state_before: dict, state_after: dict) -> str:
    before_scene = BOT3_SCENES.get(_normalize_story_scene(state_before.get("current_scene")), {}).get("title", "")
    after_scene = BOT3_SCENES.get(_normalize_story_scene(state_after.get("current_scene")), {}).get("title", "")
    if not before_scene:
        before_scene = "未知场景"
    if not after_scene:
        after_scene = before_scene
    return f"【剧情推进】当前场景-{before_scene}；新场景-{after_scene}"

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
        "GROK_CHAT_MODEL", "GROK_API_KEY", "DASHSCOPE_API_KEY", "SNAP_CHAT_BACKEND", "SNAP_DISABLE_LAN_FALLBACK",
        "MEMORY_MAX_CONTEXT_CHARS", "MEMORY_FLUSH_HISTORY_TURNS", "MEMORY_FLUSH_ESTIMATED_TOKENS",
        "MEMORY_INDEX_PATH", "MEMORY_EMBEDDING_PROVIDER", "MEMORY_MAX_RESULTS", "MEMORY_MAX_SNIPPET_CHARS",
        "STORY_LLM_SCENE_RECONCILE",
        "FORCE_TWO_PERSON_ZERO",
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
        "/start": "Welcome message; lists /snap." if not IS_BOT4 else "Start note mode.",
        "/clear": "Clear this chat's history and global long-term memory (MEMORY.md, memory/*.md, vector index).",
    }
    if IS_BOT4:
        commands["/check"] = "Check pending rewritten notes and confirm one by one."
        commands["/r"] = "Confirm current rewritten note and store it in vector memory."
        commands["/memory"] = "Send today's memory notes (.md files) as attachments."
    else:
        commands["/snap"] = f"Generate Visual Snapshot (story + {_dp.SNAP_NUM_IMAGES} images) from the last 2 turns + context."
        if _bot_id in {"bot_1", "bot_3"}:
            commands["/self"] = "Generate a stylized self-portrait image that matches the active persona."
            commands["/now"] = "Generate 2 now images from current status: Spice and Regular."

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
    """Load persisted chat states from JSON. Returns per-chat dict with history, prompt, and optional story_state."""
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
            story_state = _sanitize_story_state(v.get("story_state")) if IS_BOT_STORY_ENABLED else None
            raw_note = v.get("bot4_raw_note")
            draft_note = v.get("bot4_draft_note")
            mode = v.get("bot4_mode")
            if mode != BOT4_PENDING_MODE:
                mode = "idle"
            queue = v.get("bot4_note_queue")
            normalized_queue: list[dict[str, str]] = []
            if isinstance(queue, list):
                for item in queue:
                    if not isinstance(item, dict):
                        continue
                    raw_val = item.get("raw_note")
                    draft_val = item.get("draft_note")
                    if not isinstance(raw_val, str):
                        raw_val = ""
                    if not isinstance(draft_val, str):
                        draft_val = ""
                    raw_val = raw_val.strip()
                    draft_val = draft_val.strip()
                    if not raw_val and not draft_val:
                        continue
                    normalized_queue.append({"raw_note": raw_val, "draft_note": draft_val})
                    if len(normalized_queue) >= 64:
                        break

            if mode == BOT4_PENDING_MODE and normalized_queue:
                raw_note = normalized_queue[0].get("raw_note", raw_note)
                draft_note = normalized_queue[0].get("draft_note", draft_note)

            if not isinstance(raw_note, str):
                raw_note = ""
            if not isinstance(draft_note, str):
                draft_note = ""
            last_now_raw = v.get("last_now_visual_fields")
            if not isinstance(last_now_raw, dict):
                last_now_raw = {}
            last_now_visual_fields = {
                "character_desc_and_attire": _as_str(last_now_raw.get("character_desc_and_attire")),
                "expression_pose": _as_str(last_now_raw.get("expression_pose")),
                "scene_info": _as_str(last_now_raw.get("scene_info")),
            }
            out[cid] = {
                "history": history,
                "character_prompt": prompt,
                "last_snap_entry_count": last_snap,
                "story_state": story_state,
                "last_now_visual_fields": last_now_visual_fields,
                "bot4_raw_note": raw_note,
                "bot4_draft_note": draft_note,
                "bot4_mode": mode,
                "bot4_note_queue": normalized_queue,
            }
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
            if IS_BOT_STORY_ENABLED:
                last_now = state.get("last_now_visual_fields") or {}
                if isinstance(last_now, dict):
                    raw[str(cid)]["last_now_visual_fields"] = {
                        "character_desc_and_attire": _as_str(last_now.get("character_desc_and_attire")),
                        "expression_pose": _as_str(last_now.get("expression_pose")),
                        "scene_info": _as_str(last_now.get("scene_info")),
                    }
                else:
                    raw[str(cid)]["last_now_visual_fields"] = {
                        "character_desc_and_attire": "",
                        "expression_pose": "",
                        "scene_info": "",
                    }
            if IS_BOT_STORY_ENABLED:
                raw[str(cid)]["story_state"] = _sanitize_story_state(state.get("story_state"))
            if IS_BOT4:
                raw[str(cid)]["bot4_raw_note"] = state.get("bot4_raw_note") or ""
                raw[str(cid)]["bot4_draft_note"] = state.get("bot4_draft_note") or ""
                raw[str(cid)]["bot4_mode"] = state.get("bot4_mode") or "idle"
                raw[str(cid)]["bot4_note_queue"] = state.get("bot4_note_queue") or []
        with open(TELEGRAM_STATES_FILE, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=0)
    except Exception:
        pass


user_states = {}
user_states.update(_load_states())

TELEGRAM_MAX_MESSAGE_LENGTH = 4096
TELEGRAM_MAX_CAPTION_LENGTH = 1024
TELEGRAM_SEND_TIMEOUT_SEC = float(os.environ.get("TELEGRAM_SEND_TIMEOUT_SEC", "20").strip() or 20)
SNAP_GENERATION_TIMEOUT_SEC = float(
    os.environ.get("SNAP_GENERATION_TIMEOUT_SEC", "300").strip() or 300
)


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


def _normalize_report_path(raw_path: str, fallback_output_dir: str | None = None) -> str:
    candidate = (raw_path or "").strip().strip("`'\"")
    if not candidate:
        return ""

    candidates: list[str] = [os.path.normpath(candidate)]
    if not os.path.isabs(candidate):
        candidates.append(os.path.normpath(os.path.join(os.getcwd(), candidate)))
        if fallback_output_dir:
            candidates.append(os.path.normpath(os.path.join(fallback_output_dir, candidate)))

    for path_text in candidates:
        try:
            path_obj = Path(path_text)
            if path_obj.is_file():
                try:
                    return str(path_obj.resolve())
                except Exception:
                    return str(path_obj)
        except Exception:
            continue
    return ""


async def send_report_file(bot, chat_id: int, report_path: str, caption: str = "") -> bool:
    normalized_report_path = _normalize_report_path(report_path)
    if not normalized_report_path:
        _log(f"send_report_file: report not found for chat {chat_id}: {report_path!r}")
        return False

    clean_caption = (caption or "").strip()
    if len(clean_caption) > TELEGRAM_MAX_CAPTION_LENGTH:
        clean_caption = clean_caption[:TELEGRAM_MAX_CAPTION_LENGTH]

    try:
        with open(normalized_report_path, "rb") as f:
            await asyncio.wait_for(
                bot.send_document(
                    chat_id=chat_id,
                    document=f,
                    filename=os.path.basename(normalized_report_path),
                    caption=clean_caption,
                ),
                timeout=TELEGRAM_SEND_TIMEOUT_SEC,
            )
            return True
    except Exception as e:  # noqa: BLE001
        _log(f"send_report_file failed for chat {chat_id}: {e}")
        return False


def get_state(chat_id: int):
    if chat_id not in user_states:
        user_states[chat_id] = {
            "history": [],
            "character_prompt": DEFAULT_PERSONA,
            "last_snap_entry_count": None,
            "story_state": _default_story_state() if IS_BOT_STORY_ENABLED else None,
            "last_now_visual_fields": {
                "character_desc_and_attire": "",
                "expression_pose": "",
                "scene_info": "",
            },
        }
    elif IS_BOT_STORY_ENABLED and not isinstance(user_states[chat_id].get("story_state"), dict):
        user_states[chat_id]["story_state"] = _default_story_state()
    last_now = user_states[chat_id].get("last_now_visual_fields")
    if not isinstance(last_now, dict):
        last_now = {}
    user_states[chat_id]["last_now_visual_fields"] = {
        "character_desc_and_attire": _as_str(last_now.get("character_desc_and_attire")),
        "expression_pose": _as_str(last_now.get("expression_pose")),
        "scene_info": _as_str(last_now.get("scene_info")),
    }
    if IS_BOT4:
        if not isinstance(user_states[chat_id].get("bot4_mode"), str):
            user_states[chat_id]["bot4_mode"] = "idle"
        if not isinstance(user_states[chat_id].get("bot4_raw_note"), str):
            user_states[chat_id]["bot4_raw_note"] = ""
    if not isinstance(user_states[chat_id].get("bot4_draft_note"), str):
        user_states[chat_id]["bot4_draft_note"] = ""
        queue = user_states[chat_id].get("bot4_note_queue")
        if not isinstance(queue, list):
            queue = []
            user_states[chat_id]["bot4_note_queue"] = queue
        sanitized_queue: list[dict[str, str]] = []
        for item in queue:
            if not isinstance(item, dict):
                continue
            raw_note = item.get("raw_note")
            draft_note = item.get("draft_note")
            if not isinstance(raw_note, str) or not isinstance(draft_note, str):
                continue
            if not raw_note.strip() and not draft_note.strip():
                continue
            sanitized_queue.append({"raw_note": raw_note.strip(), "draft_note": draft_note.strip()})
        user_states[chat_id]["bot4_note_queue"] = sanitized_queue
        if user_states[chat_id].get("bot4_mode") == BOT4_PENDING_MODE and not sanitized_queue:
            user_states[chat_id]["bot4_mode"] = "idle"
            user_states[chat_id]["bot4_raw_note"] = ""
            user_states[chat_id]["bot4_draft_note"] = ""
    return user_states[chat_id]


def _get_bot4_lock(chat_id: int) -> asyncio.Lock:
    lock = _bot4_state_locks.get(chat_id)
    if lock is None:
        lock = asyncio.Lock()
        _bot4_state_locks[chat_id] = lock
    return lock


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
    if "podcast" in lower or "podcast format" in lower:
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


def _is_web_search_intent(text: str) -> bool:
    """True when user asks for an explicit web search task."""
    lower = (text or "").lower()
    if not lower:
        return False

    # Keep knowledge questions in normal chat mode.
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

    triggers = (
        "web search",
        "web_search",
        "internet search",
        "online research",
        "research from web",
        "search from web",
        "web based research",
        "web-based research",
        "网络搜索",
        "网络检索",
        "在线研究",
        "在线检索",
    )
    if not any(t in lower for t in triggers):
        return False

    request_verbs = (
        "help me",
        "can you",
        "could you",
        "please",
        "run",
        "start",
        "do",
        "search",
        "research",
        "查",
        "查一查",
        "找",
        "请",
        "给我",
    )
    return any(v in lower for v in request_verbs)


def _extract_web_search_query(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""

    patterns = [
        r"(?i)web[_\-\s]*search\s*(?:on|about|for)?\s*[:：]?\s*(.+)",
        r"(?i)internet\s+search\s*(?:on|about|for)?\s*[:：]?\s*(.+)",
        r"(?i)online\s+research\s*(?:on|about|for)?\s*[:：]?\s*(.+)",
        r"(?i)research\s+from\s+web\s*[:：]?\s*(.+)",
        r"(?i)search\s+from\s+web\s*[:：]?\s*(.+)",
        r"(?i)网络搜索\s*[:：]?\s*(.+)",
        r"(?i)网络检索\s*[:：]?\s*(.+)",
        r"(?i)在线研究\s*[:：]?\s*(.+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, raw, flags=re.I)
        if m:
            return m.group(1).strip().strip("`\"'")

    lowered = raw.lower()
    if "web search" in lowered:
        return raw[lowered.find("web search") + len("web search"):].strip(" :：、,:-")
    if "web_search" in lowered:
        return raw[lowered.find("web_search") + len("web_search"):].strip(" :：、,:-")
    if "internet search" in lowered:
        return raw[lowered.find("internet search") + len("internet search"):].strip(" :：、,:-")
    if "online research" in lowered:
        return raw[lowered.find("online research") + len("online research"):].strip(" :：、,:-")
    if "research from web" in lowered:
        return raw[lowered.find("research from web") + len("research from web"):].strip(" :：、,:-")
    if "search from web" in lowered:
        return raw[lowered.find("search from web") + len("search from web"):].strip(" :：、,:-")

    return ""


def _coerce_max_items(raw: str | int | float | None, default: int = 12, min_value: int = 5, max_value: int = 25) -> int:
    if isinstance(raw, bool):
        return default
    try:
        value = int(raw)  # type: ignore[arg-type]
    except Exception:
        return default
    if value < min_value:
        return min_value
    if value > max_value:
        return max_value
    return value


async def _handle_skill_invocation_message(
    bot,
    chat_id: int,
    state: dict,
    user_msg: str,
) -> bool:
    if not user_msg:
        return False
    if "[[skill:" not in user_msg.lower():
        return False

    parsed = _cb._parse_skill_invocation(user_msg)
    if not parsed:
        return False
    skill_name, args = parsed
    if not skill_name:
        return False

    executable = _cb.get_executable_skills()
    normalized_skill = skill_name.strip().lower()
    output_dir = None
    request = (user_msg or "").strip()

    if normalized_skill == "web search":
        if "Web Search" not in executable:
            return False
        query = (args.get("query") or args.get("q") or "").strip()
        if not query:
            query = _extract_web_search_query(user_msg)
        if not query:
            await send_text_chunked(
                bot,
                chat_id,
                "I can run web search for you, but I need a query, for example: [[SKILL:Web Search]]query=AI safety[[/SKILL]].",
            )
            return True
        max_items = _coerce_max_items(args.get("max_items"), default=12)
        output_dir = _resolve_skill_output_dir("web_search")
        ack = f"Got it. I started a background web search: {query}. You can keep chatting; I will send the report when it is ready."
        state["history"] = list(state["history"]) + [(user_msg, ack)]
        _append_conversation_log(state["character_prompt"], user_msg, ack)
        await send_text_chunked(bot, chat_id, ack)
        asyncio.create_task(
            _run_web_search_and_send(
                bot,
                chat_id,
                state["character_prompt"] or "",
                query,
                max_items=max_items,
                output_dir=output_dir,
            )
        )
        return True

    if normalized_skill == "company research":
        if "Company Research" not in executable:
            return False
        company = (args.get("company") or args.get("name") or args.get("query") or "").strip()
        if not company:
            await send_text_chunked(
                bot,
                chat_id,
                "I can run company research for you. Please provide a company name, for example: [[SKILL:Company Research]]company=OpenAI[[/SKILL]].",
            )
            return True
        depth = (args.get("depth") or _infer_research_depth(request)).strip() or "standard"
        output_dir = _resolve_skill_output_dir("company_research")
        ack = f"Got it. I started a background company report for {company} ({depth}). You can keep chatting; I will send the report when it is ready."
        state["history"] = list(state["history"]) + [(user_msg, ack)]
        _append_conversation_log(state["character_prompt"], user_msg, ack)
        await send_text_chunked(bot, chat_id, ack)
        asyncio.create_task(
            _run_company_research_and_send(bot, chat_id, state["character_prompt"] or "", company, depth, output_dir=output_dir)
        )
        return True

    if normalized_skill == "public financial analysis":
        if "Public Financial Analysis" not in executable:
            return False
        company = (args.get("company") or args.get("name") or args.get("query") or "").strip()
        if not company:
            await send_text_chunked(
                bot,
                chat_id,
                "I can run this in background. Please share a public company (ticker or company name).",
            )
            return True
        depth = (args.get("depth") or _infer_research_depth(request)).strip() or "standard"
        output_dir = _resolve_skill_output_dir("public_financial_analysis")
        request_text = (args.get("request") or request).strip()
        ack = (
            f"Got it. I started a background public financial analysis for {company} ({depth}). "
            "You can keep chatting; I will send the report when it is ready."
        )
        state["history"] = list(state["history"]) + [(user_msg, ack)]
        _append_conversation_log(state["character_prompt"], user_msg, ack)
        await send_text_chunked(bot, chat_id, ack)
        asyncio.create_task(
            _run_public_financial_analysis_and_send(
                bot,
                chat_id,
                state["character_prompt"] or "",
                company,
                depth,
                request_text,
                output_dir,
            )
        )
        return True

    if normalized_skill in {"report review", "report recall", "reports review", "reports lookup", "report lookup"}:
        query = _extract_report_query_args(request, args)
        if not query:
            await send_text_chunked(
                bot,
                chat_id,
                (
                    "I can review reports for you. Provide the topic in the skill body, for example:\n"
                    "[[SKILL:Report Review]]question=Compare A vs B company research in last 2 days[[/SKILL]]"
                ),
            )
            return True
        reply, err = await asyncio.to_thread(_answer_from_reports_only, query)
        if err:
            await send_text_chunked(
                bot,
                chat_id,
                f"Failed to read reports: {err}",
            )
            return True
        if not reply:
            await send_text_chunked(
                bot,
                chat_id,
                "No matching report content was found for that request.",
            )
            return True
        state["history"] = list(state["history"]) + [(request, reply)]
        _append_conversation_log(state["character_prompt"], request, reply)
        _save_states()
        await send_text_chunked(bot, chat_id, reply)
        return True

    return False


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


def _is_reports_folder_query(text: str) -> bool:
    if _bot_id != "research_bot":
        return False
    lower = (text or "").lower()
    if not lower:
        return False
    trigger_keywords = (
        "news summary",
        "news digest",
        "news roundup",
        "company research",
        "research report",
        "due diligence",
        "dd report",
        "investment memo",
        "public analysis",
        "company comparison",
        "compare",
        "comparison",
        "similarity",
        "vs",
        "podcast",
        "summarize",
        "summary",
        "总结",
        "汇总",
        "新闻",
        "新闻汇总",
        "新闻摘要",
        "报告",
        "对比",
        "研究",
    )
    return any(k in lower for k in trigger_keywords)


def _is_podcast_request(text: str) -> bool:
    lower = (text or "").lower()
    if not lower:
        return False
    return any(k in lower for k in ("podcast", "播客", "音频", "口播", "播报"))


def _extract_report_review_query(text: str) -> str:
    if not text:
        return ""
    raw = (text or "").strip()
    m = re.search(r"\[\[skill:\s*report review\s*\]\](.*?)\[\[/skill\]\]", raw, flags=re.I | re.S)
    if m:
        body = m.group(1).strip()
        if body:
            return body
    return raw


def _extract_report_query_args(text: str, args: dict[str, str] | None) -> str:
    if not isinstance(args, dict):
        return _extract_report_review_query(text)
    query = (args.get("query") or args.get("q") or args.get("question") or args.get("topic") or "").strip()
    if query:
        return query
    return _extract_report_review_query(text)


def _report_feature_from_query(text: str) -> str:
    lower = (text or "").lower()
    if any(k in lower for k in ("news summary", "news roundup", "新闻", "新闻汇总", "新闻摘要", "新闻周报", "今日新闻", "今天", "yesterday", "today")):
        return "news_summary"
    if any(k in lower for k in ("company research", "research report", "due diligence", "dd report", "投资", "尽调", "研究报告", "投研", "研究")):
        return "company_research"
    if any(k in lower for k in ("public analysis", "public financial", "public financial analysis", "财务", "财务分析", "财报")):
        return "public_financial_analysis"
    if any(k in lower for k in ("web search", "search", "web", "搜索", "调研", "from web", "web search")):
        return "web_search"
    return ""


def _extract_report_date_tokens(text: str) -> list[str]:
    if not text:
        return []
    lower = (text or "").lower()
    tokens: list[str] = []
    if re.search(r"\b(today|today's|今日|今天)\b", lower):
        tokens.append(datetime.now().strftime("%Y-%m-%d"))
    if re.search(r"\b(yesterday|昨日|昨天|昨日新闻)\b", lower):
        tokens.append((datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d"))

    explicit = re.search(r"\b(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})\b", text)
    if explicit:
        tokens.append(f"{int(explicit.group(1)):04d}-{int(explicit.group(2)):02d}-{int(explicit.group(3)):02d}")
    return sorted(set(tokens), reverse=True)


def _extract_report_entities(text: str) -> list[str]:
    if not text:
        return []
    raw = re.sub(r"[\n\r]+", " ", text)
    entities: list[str] = []
    candidates = re.findall(
        r"([A-Za-z0-9\u4e00-\u9fff][^,;\u3002\u002e!?]{0,80}?)\s*(?:vs|v\.?s\.?|versus|对比|比较|和|与)\s*([A-Za-z0-9\u4e00-\u9fff][^,;\u3002\u002e!?]{0,80}?)",
        raw,
        flags=re.I,
    )
    stop = ("and", "or", "the", "a", "an", "on", "of", "for", "news", "summary", "report", "company", "research", "public", "financial", "analysis", "vs", "versus", "with", "and")
    for a, b in candidates:
        for item in (a, b):
            cleaned = re.sub(r"\s+", " ", item).strip().strip(" ,;:。,.!?\u3002\u3001")
            cleaned = re.sub(r"\b(?:from|of|on|for|and|or|with|and|the|a|an)\b", "", cleaned, flags=re.I).strip()
            if cleaned and len(cleaned) >= 2 and cleaned not in stop:
                entities.append(cleaned)
    if not entities:
        return []
    # 去重且保留顺序
    dedup: list[str] = []
    for e in entities:
        if e not in dedup:
            dedup.append(e)
    return dedup[:4]


def _report_search_roots() -> list[str]:
    if _bot_id != "research_bot":
        return []
    roots: list[str] = []
    seen: set[str] = set()
    candidates: list[Path] = []

    explicit_root = (os.environ.get("REPORTS_ROOT") or "").strip()
    if explicit_root:
        candidates.append(Path(explicit_root).expanduser())
    workspace = (os.environ.get("CHATBOT_WORKSPACE") or "").strip()
    if workspace:
        candidates.append(Path(workspace).expanduser())
    else:
        workspace_dir = getattr(_cb, "WORKSPACE_DIR", None)
        if workspace_dir:
            candidates.append(Path(workspace_dir))

    if not candidates:
        candidates.append(Path(".").resolve())

    for base in candidates:
        reports_dir = (base / "reports").resolve()
        if reports_dir.exists():
            resolved = str(reports_dir)
            if resolved not in seen:
                roots.append(resolved)
                seen.add(resolved)
    if not roots and workspace:
        candidates_dir = Path(workspace).expanduser()
        if (candidates_dir / "runtime_reports").exists():
            resolved = str((candidates_dir / "runtime_reports").resolve())
            if resolved not in seen:
                roots.append(resolved)
                seen.add(resolved)
    return roots


def _read_report_snippet(report_path: Path, max_chars: int = 3800) -> str:
    try:
        text = report_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    if not text:
        return ""
    if len(text) <= max_chars:
        return text.strip()
    return text[:max_chars].rstrip() + "\n\n[truncated]"


def _find_relevant_report_paths(
    query: str,
    *,
    top_k: int = 3,
    max_scan_paths: int = 300,
) -> list[str]:
    if _bot_id != "research_bot":
        return []
    feature = _report_feature_from_query(query)
    date_tokens = set(_extract_report_date_tokens(query))
    entities = [e.lower() for e in _extract_report_entities(query)]
    ql = (query or "").lower()
    token_set = set(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,20}", ql))
    candidates: list[tuple[int, float, Path]] = []
    scanned = 0

    for root in _report_search_roots():
        root_path = Path(root)
        if not root_path.exists():
            continue
        for p in root_path.rglob("*.md"):
            if scanned >= max_scan_paths:
                break
            scanned += 1
            pname = p.name.lower()
            pstr = str(p).lower()
            score = 0
            if feature and feature in pstr:
                score += 6
            if not feature:
                score += 2
            for tok in token_set:
                if tok in pstr:
                    score += 2
            for ent in entities:
                if ent and ent in pstr:
                    score += 4
            for dt in date_tokens:
                if dt and dt in pstr:
                    score += 5
            if "news_summary" in feature or "public financial" in feature:
                # slight preference for matching requested feature and modern filenames
                if feature and feature in pstr:
                    score += 1
            if score > 0:
                try:
                    mtime = p.stat().st_mtime
                except Exception:
                    mtime = 0
                candidates.append((score, mtime, p))

        if scanned >= max_scan_paths:
            break

    if not candidates:
        return []

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    uniq: list[str] = []
    for score, _, p in candidates:
        try:
            pstr = str(p.resolve())
        except Exception:
            pstr = str(p)
        if pstr not in uniq:
            uniq.append(pstr)
        if len(uniq) >= top_k:
            break
    return uniq


def _answer_from_reports_only(user_msg: str) -> tuple[str, str]:
    if _bot_id != "research_bot":
        return "", "Report lookup is only enabled for research_bot."
    if not _is_reports_folder_query(user_msg):
        return "", "Please ask report-related questions such as summary, comparison, or similarity first."

    report_paths = _find_relevant_report_paths(user_msg)
    if not report_paths:
        feature = _report_feature_from_query(user_msg)
        hint = ""
        if feature == "news_summary":
            hint = " (try asking me to run: news summary first)"
        elif feature == "company_research":
            hint = " (try asking me to run: company research Company Name first)"
        return "", f"没有在 reports 文件夹里找到合适的报告，无法直接回答这个问题{hint}。"

    chunks: list[str] = []
    for p in report_paths:
        text = _read_report_snippet(Path(p), max_chars=4200)
        if text:
            chunks.append(f"Source: {p}\n{text}")
    if not chunks:
        return "", "报告文件无法读取。"

    report_bundle = "\n\n".join(chunks)
    language = _detect_query_language(user_msg)
    if language == "中文":
        lang_instruction = "请仅使用下列报告内容作答，不要凭空推断。"
    elif language == "English":
        lang_instruction = "Answer strictly from the report content below; do not invent facts."
    elif language == "日语":
        lang_instruction = "以下のレポート本文のみを根拠として、推測はしないで答えてください。"
    else:
        lang_instruction = "Answer in the user's language using only the report content below."
    if _is_podcast_request(user_msg):
        output_instruction = (
            "Format as podcast narration: opener, 3-5 concise segments with transitions, and a short outro with takeaways."
        )
    else:
        output_instruction = "Use clear sections and include a practical next-step checklist."

    system = (
        "你是投研信息助理。任务：基于给定报告内容回答问题，并且清晰、可执行。"
        "若资料不完整或缺失，请直接指出\"材料不足\"，并给出可继续补充的建议。"
        f"{lang_instruction}"
        f"{output_instruction}"
    )
    user_prompt = (
        "问题：\n"
        f"{user_msg}\n\n"
        "可用报告（优先使用最相关内容）：\n\n"
        f"{report_bundle}\n\n"
        "请只使用上述内容，不要添加未给出事实。可输出结构化建议、对比结论与下一步建议。"
    )

    reply, err = _build_single_turn_chat(
        system,
        user_prompt,
        chat_backend="grok",
        xai_key=(os.environ.get("XAI_API_KEY") or "").strip(),
        temperature=0.25,
        max_tokens=1600,
    )
    if err:
        return "", err
    reply = (reply or "").strip()
    if not reply:
        return "", "材料不足，暂时无法回答。"
    return reply, ""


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
    path_patterns = (
        rf"\[{re.escape(marker)}\]\s*(?:报告已保存至|报告已保存到|Saved to|Saved into|Saved at)[:：]\s*`?([^\r\n`]+)`?",
        rf"(?:报告已保存至|报告已保存到|Saved to|Saved into|Saved at)[:：]\s*`?([^\r\n`]+)`?",
        rf"\[{re.escape(marker)}\]\s*REPORT_PATH\s*[:：]\s*`?([^\r\n`]+)`?",
        r"Saved path[:：]\s*`?([^\r\n`]+)`?",
    )
    for pat in path_patterns:
        path_m = re.search(pat, output, flags=re.I)
        if path_m:
            path = path_m.group(1).strip()
            break
    if not path:
        for line in output.splitlines():
            line = line.strip()
            if line.lower().startswith("saved to") or line.lower().startswith("saved into"):
                maybe_path = line.split(":", 1)[-1].strip()
                if maybe_path:
                    path = maybe_path.strip("`'\"")
                    break

    body_m = re.search(
        rf"\[{re.escape(marker)}\]\s*REPORT_BEGIN\s*(.*?)\s*\[{re.escape(marker)}\]\s*REPORT_END",
        output,
        flags=re.S,
    )
    report = body_m.group(1).strip() if body_m else output
    return report, path


def _latest_markdown_report(output_dir: str | None, *, filename_contains: str = "") -> str:
    if not output_dir or not os.path.isdir(output_dir):
        return ""
    try:
        primary_candidates: list[tuple[float, str]] = []
        fallback_candidates: list[tuple[float, str]] = []
        target = filename_contains.lower() if filename_contains else ""
        for name in os.listdir(output_dir):
            if not name.lower().endswith(".md"):
                continue
            full_path = os.path.join(output_dir, name)
            if not os.path.isfile(full_path):
                continue
            try:
                mtime = os.path.getmtime(full_path)
            except OSError:
                continue
            candidate = (mtime, full_path)
            if target and target in name.lower():
                primary_candidates.append(candidate)
            else:
                fallback_candidates.append(candidate)
        if target and primary_candidates:
            primary_candidates.sort(reverse=True, key=lambda x: x[0])
            return primary_candidates[0][1]
        if fallback_candidates:
            fallback_candidates.sort(reverse=True, key=lambda x: x[0])
            return fallback_candidates[0][1]
        return ""
    except Exception:
        return ""


def _extract_report_and_path(
    skill_output: str,
    marker: str,
    output_dir: str | None = None,
) -> tuple[str, str]:
    # Backward compatible helper used by existing company-research flow.
    output = (skill_output or "").strip()
    if not output or not marker:
        return "", ""
    report, path = _extract_skill_report_and_path(output, marker)
    normalized_path = _normalize_report_path(path, fallback_output_dir=output_dir)
    if normalized_path:
        return report, normalized_path
    fallback_path = _latest_markdown_report(output_dir, filename_contains=marker)
    return report, fallback_path


def _resolve_skill_output_dir(feature_dir: str) -> str:
    explicit_root = (os.environ.get("REPORTS_ROOT") or "").strip()
    if explicit_root:
        base_dir = Path(explicit_root).expanduser()
    else:
        workspace = (os.environ.get("CHATBOT_WORKSPACE") or "").strip()
        if workspace:
            base_dir = Path(workspace)
        else:
            workspace_dir = getattr(_cb, "WORKSPACE_DIR", None)
            base_dir = Path(workspace_dir) if workspace_dir else Path(".")

    try:
        reports_root = base_dir / "reports"
        if reports_root.is_dir():
            return str((reports_root / feature_dir).resolve())
        if reports_root.is_symlink():
            return str((base_dir / "runtime_reports" / feature_dir).resolve())
        return str((base_dir / "reports" / feature_dir).resolve())
    except Exception:
        fallback_base = base_dir if "base_dir" in locals() and isinstance(base_dir, Path) else Path(os.getcwd())
        return str((fallback_base / feature_dir).resolve())


def _export_report_path(saved_path: str, feature: str) -> str:
    if not _report_export_enabled():
        return ""
    if not saved_path or not os.path.isfile(saved_path):
        return ""

    feature_slug = _slugify_export_segment(feature)
    bot_slug = _slugify_export_segment(_bot_id or "default")
    target = _report_export_target()
    if target not in {"s3", "aws"}:
        _log(f"Unknown REPORT_EXPORT_TARGET value: {target}")
        return ""

    if target == "s3":
        return _export_report_to_s3(saved_path, feature_slug, bot_slug)

    return ""


def _export_report_to_s3(saved_path: str, feature_slug: str, bot_slug: str) -> str:
    bucket = (os.environ.get("REPORT_EXPORT_S3_BUCKET") or "").strip()
    if not bucket:
        _log("REPORT_EXPORT_S3_BUCKET is not set; skipping report export.")
        return ""

    prefix = (os.environ.get("REPORT_EXPORT_S3_PREFIX") or "").strip().strip("/")
    region = (os.environ.get("REPORT_EXPORT_AWS_REGION") or "").strip()
    endpoint_url = (os.environ.get("REPORT_EXPORT_AWS_ENDPOINT_URL") or "").strip()
    access_key = (os.environ.get("REPORT_EXPORT_AWS_ACCESS_KEY_ID") or "").strip()
    secret_key = (os.environ.get("REPORT_EXPORT_AWS_SECRET_ACCESS_KEY") or "").strip()
    session_token = (os.environ.get("REPORT_EXPORT_AWS_SESSION_TOKEN") or "").strip()
    use_presigned = _is_truthy_env(os.environ.get("REPORT_EXPORT_S3_PRESIGNED_URLS", "1"))
    presign_seconds = int((os.environ.get("REPORT_EXPORT_S3_PRESIGN_SECONDS") or "86400").strip() or "86400")
    public_base_url = (os.environ.get("REPORT_EXPORT_S3_PUBLIC_BASE_URL") or "").strip().rstrip("/")

    try:
        import boto3
    except ModuleNotFoundError:
        _log("boto3 is not installed. Add boto3 to requirements.txt to enable report export.")
        return ""

    source = Path(saved_path)
    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    object_name = f"{stamp}_{source.name}"

    key_parts: list[str] = []
    if prefix:
        key_parts.append(prefix)
    key_parts.extend([bot_slug, feature_slug, object_name])
    object_key = "/".join(key_parts)

    client_kwargs = {}
    if region:
        client_kwargs["region_name"] = region
    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url
    if access_key and secret_key:
        client_kwargs["aws_access_key_id"] = access_key
        client_kwargs["aws_secret_access_key"] = secret_key
        if session_token:
            client_kwargs["aws_session_token"] = session_token

    try:
        client = boto3.client("s3", **client_kwargs)
        client.upload_file(str(source), bucket, object_key)
    except Exception as exc:
        _log(f"Failed to upload report {saved_path} to s3://{bucket}/{object_key}: {exc}")
        return ""

    if use_presigned:
        try:
            url = client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": object_key},
                ExpiresIn=max(300, presign_seconds),
            )
            return url
        except Exception as exc:
            _log(f"Failed to generate presigned URL for s3://{bucket}/{object_key}: {exc}")

    if public_base_url:
        return f"{public_base_url}/{bucket}/{object_key}"
    return f"s3://{bucket}/{object_key}"


async def _run_company_research_and_send(
    bot,
    chat_id: int,
    character_prompt: str,
    company: str,
    depth: str,
    output_dir: str | None = None,
) -> None:
    timeout = int(os.environ.get("SKILL_EXEC_TIMEOUT", "900"))
    args = {"company": company, "depth": depth}
    if output_dir:
        args["output"] = output_dir
    output = await asyncio.to_thread(
        _cb.execute_skill_script,
        "Company Research",
        args,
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

    report, path = _extract_report_and_path(output, "company_research", output_dir=output_dir)
    done_msg = f"Company report is ready for {company} ({depth})."
    if path:
        done_msg += f"\nSaved to: {path}"
        export_ref = await asyncio.to_thread(_export_report_path, path, "company_research")
        if export_ref:
            done_msg += f"\nSynced to: {export_ref}"
        if await asyncio.to_thread(_report_email_send, path, "Company research", report_body=report[:3000]):
            done_msg += f"\nEmail sent to: {_email_targets()}"
    sent = await send_report_file(bot, chat_id, path or "", f"Company research: {company} ({depth})")
    if not sent:
        if path:
            await send_text_chunked(bot, chat_id, f"Attachment failed. Please check file directly: {path}")
        else:
            await send_text_chunked(bot, chat_id, "Attachment failed and no report file path was returned.")
    await send_text_chunked(bot, chat_id, done_msg)
    _append_conversation_log(character_prompt or "", f"[Background company research] {company} ({depth})", done_msg)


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

    report, path = _extract_report_and_path(
        output,
        "public_financial_analysis",
        output_dir=output_dir,
    )
    done_msg = f"Public financial analysis is ready for {company} ({depth})."
    if path:
        done_msg += f"\nSaved to: {path}"
        export_ref = await asyncio.to_thread(_export_report_path, path, "public_financial_analysis")
        if export_ref:
            done_msg += f"\nSynced to: {export_ref}"
        if await asyncio.to_thread(_report_email_send, path, "Public financial analysis", report_body=report[:3000]):
            done_msg += f"\nEmail sent to: {_email_targets()}"
    sent = await send_report_file(bot, chat_id, path or "", f"Public financial analysis: {company} ({depth})")
    if not sent:
        if path:
            await send_text_chunked(bot, chat_id, f"Attachment failed. Please check file directly: {path}")
        else:
            await send_text_chunked(bot, chat_id, "Attachment failed and no report path was returned.")
    await send_text_chunked(bot, chat_id, done_msg)
    _append_conversation_log(character_prompt or "", f"[Background public financial analysis] {company} ({depth})", done_msg)


async def _run_news_summary_and_send(
    bot,
    chat_id: int,
    character_prompt: str,
    timezone_label: str,
    date_token: str,
    topics: str,
    query_text: str,
    output_dir: str | None = None,
) -> None:
    timeout = int(os.environ.get("SKILL_EXEC_TIMEOUT", "900"))
    args = {"timezone": timezone_label, "date": date_token, "topics": topics, "query": query_text}
    if output_dir:
        args["output"] = output_dir
    output = await asyncio.to_thread(
        _cb.execute_skill_script,
        "News Summary",
        args,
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

    report, path = _extract_report_and_path(output, "news_summary", output_dir=output_dir)
    done_msg = f"News summary is ready for {date_token} ({timezone_label})."
    if path:
        done_msg += f"\nSaved to: {path}"
        export_ref = await asyncio.to_thread(_export_report_path, path, "news_summary")
        if export_ref:
            done_msg += f"\nSynced to: {export_ref}"
        if await asyncio.to_thread(_report_email_send, path, "News summary", report_body=report[:3000]):
            done_msg += f"\nEmail sent to: {_email_targets()}"
    sent = await send_report_file(bot, chat_id, path or "", f"News summary: {date_token} ({timezone_label})")
    if not sent:
        if path:
            await send_text_chunked(bot, chat_id, f"Attachment failed. Please check file directly: {path}")
        else:
            await send_text_chunked(bot, chat_id, "Attachment failed and no report path was returned.")
    await send_text_chunked(bot, chat_id, done_msg)
    _append_conversation_log(
        character_prompt or "",
        f"[Background news summary] {date_token} ({timezone_label})",
        done_msg,
    )


async def _run_web_search_and_send(
    bot,
    chat_id: int,
    character_prompt: str,
    query: str,
    max_items: int = 12,
    output_dir: str | None = None,
) -> None:
    timeout = int(os.environ.get("SKILL_EXEC_TIMEOUT", "900"))
    max_items = max(6, _safe_int(str(max_items), 12))
    output_dir = output_dir or _resolve_skill_output_dir("web_search")
    output = await asyncio.to_thread(
        _cb.execute_skill_script,
        "Web Search",
        {"query": query, "output_dir": output_dir, "max_items": str(max_items)},
        timeout,
    )

    if output.startswith("[Skill exit") or output.startswith("[Skill exec error]"):
        await send_text_chunked(
            bot,
            chat_id,
            "Web search failed. I can retry if you want.\n\n" + output[:2000],
        )
        _append_conversation_log(character_prompt or "", f"[Background web search] {query}", output[:2000])
        return

    report, path = _extract_report_and_path(output, "web_search", output_dir=output_dir)
    done_msg = f"Web search report is ready: {query}"
    if path:
        done_msg += f"\nSaved to: {path}"
        export_ref = await asyncio.to_thread(_export_report_path, path, "web_search")
        if export_ref:
            done_msg += f"\nSynced to: {export_ref}"
        if await asyncio.to_thread(_report_email_send, path, "Web search", report_body=report[:3000]):
            done_msg += f"\nEmail sent to: {_email_targets()}"
    sent = await send_report_file(bot, chat_id, path or "", f"Web search: {query}")
    if not sent:
        if path:
            await send_text_chunked(bot, chat_id, f"Attachment failed. Please check file directly: {path}")
        else:
            await send_text_chunked(bot, chat_id, "Attachment failed and no report path was returned.")
    await send_text_chunked(bot, chat_id, done_msg)
    _append_conversation_log(character_prompt or "", f"[Background web search] {query}", done_msg)


def _history_to_entries(history: list) -> list[dict]:
    """Convert [(user, asst), ...] to [{user, assistant}, ...] for run_snap."""
    return [{"user": u, "assistant": a} for u, a in history]


def _entry_to_pair(entry: Any) -> tuple[str, str]:
    """Normalize a conversation entry into (user, assistant)."""
    if isinstance(entry, tuple):
        if len(entry) >= 2:
            return (str(entry[0] or ""), str(entry[1] or ""))
        if len(entry) == 1:
            return (str(entry[0] or ""), "")
        return "", ""
    if isinstance(entry, dict):
        return (str(entry.get("user", "") or ""), str(entry.get("assistant", "") or ""))
    return "", ""


def _normalize_grok_meta(raw_meta: dict[str, Any] | None) -> dict[str, str]:
    """Normalize Grok metadata dict to keys used by image/prompt records."""
    if not isinstance(raw_meta, dict):
        return {}
    out: dict[str, str] = {}
    rid = raw_meta.get("grok_response_id") or raw_meta.get("response_id") or ""
    sid = raw_meta.get("grok_session_id") or raw_meta.get("session_id") or ""
    if rid:
        out["grok_response_id"] = str(rid)
    if sid:
        out["grok_session_id"] = str(sid)
    return out


def _imagegen_log_file() -> Path:
    """Return per-bot path for image-generation prompt logs."""
    if _bot_id:
        return _script_dir / "personas" / _bot_id / "ImageGen.json"
    return _script_dir / "personas" / "ImageGen.json"


def _repair_semicolon_split_text(text: str) -> str:
    """Fix malformed text where text gets split by '；' between nearly every character."""
    t = (text or "").strip()
    if not t:
        return t
    t = re.sub(r"\s*；\s*", "；", t)
    t = re.sub(r"；{2,}", "；", t)

    chunks = [x.strip() for x in t.split("；") if x.strip()]
    if len(chunks) < 12:
        return t
    single_char_count = sum(1 for chunk in chunks if len(chunk) == 1)
    if single_char_count >= int(len(chunks) * 0.88):
        merged = "".join(chunks)
        if merged:
            return merged
    return t


def _append_image_prompt_record(trigger: str, prompt: str, extra: dict[str, Any] | None = None) -> None:
    """Append one image-generation prompt record to personas/<bot>/ImageGen.json."""
    path = _imagegen_log_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        return

    records: list[dict[str, Any]] = []
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8") or "[]")
            if isinstance(loaded, list):
                records = loaded
        except Exception:
            records = []
    if records:
        repaired_records = []
        did_repair = False
        for rec in records:
            if not isinstance(rec, dict):
                repaired_records.append(rec)
                continue
            repaired = dict(rec)
            changed = False
            for k in ("character_desc_and_attire", "expression_pose", "scene_info"):
                if isinstance(repaired.get(k), str):
                    fixed = _repair_semicolon_split_text(repaired[k])
                    if fixed != repaired[k]:
                        repaired[k] = fixed
                        changed = True
            if changed:
                did_repair = True
            repaired_records.append(repaired)
        if did_repair:
            records = repaired_records

    record: dict[str, Any] = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "trigger": trigger,
        "prompt": (prompt or "").strip(),
    }
    if extra:
        clean_extra = {}
        for k, v in extra.items():
            if not isinstance(k, str):
                continue
            if k in {"character_desc_and_attire", "expression_pose", "scene_info"} and isinstance(v, str):
                clean_extra[k] = _repair_semicolon_split_text(v)
            else:
                clean_extra[k] = v
        record.update(clean_extra)
    records.append(record)

    try:
        path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False
    return True


def _acquire_runner_lock(bot_id: str | None, token: str) -> Path | None:
    """Acquire per-bot runner lock to avoid duplicate getUpdates consumers."""
    if not isinstance(CHAT_LOG_DIR, Path):
        return None
    CHAT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    lock_name = f".{(bot_id or 'unknown').strip()}.runner.lock"
    lock_path = CHAT_LOG_DIR / lock_name
    pid = os.getpid()
    token = (token or "").strip()
    lock_payload = {
        "pid": pid,
        "bot_id": bot_id or "",
        "token_suffix": token[-6:] if len(token) > 6 else token,
        "started_at": time.time(),
    }

    try:
        if lock_path.exists():
            raw = lock_path.read_text(encoding="utf-8").strip()
            old = json.loads(raw) if raw else {}
            if isinstance(old, dict):
                old_pid = old.get("pid")
                old_bot = (old.get("bot_id") or "").strip()
                if isinstance(old_pid, int) and _is_pid_alive(old_pid) and old_bot == lock_payload["bot_id"]:
                    raise SystemExit(
                        f"[runner] Another instance ({old_pid}) is already running for {old_bot}; "
                        "abort to avoid Telegram getUpdates conflict."
                    )
    except json.JSONDecodeError:
        try:
            lock_path.unlink(missing_ok=True)
        except Exception:
            pass
    except Exception:
        pass

    try:
        lock_path.write_text(json.dumps(lock_payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        return None

    def _release_runner_lock() -> None:
        try:
            if lock_path.exists():
                raw = lock_path.read_text(encoding="utf-8").strip()
                old = json.loads(raw) if raw else {}
                if isinstance(old, dict) and int(old.get("pid", -1)) == pid:
                    lock_path.unlink(missing_ok=True)
        except Exception:
            try:
                lock_path.unlink(missing_ok=True)
            except Exception:
                pass

    atexit.register(_release_runner_lock)
    return lock_path


def _as_str(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value).strip()
    return ""


_NOW_UNKNOWN_VALUE = "未明确提及"


def _is_unknown_now_value(value: object) -> bool:
    if not isinstance(value, str):
        return True
    text = value.strip()
    return not text or text == _NOW_UNKNOWN_VALUE


def _normalize_now_visual_fields(raw: Any) -> dict[str, str]:
    values = {
        "character_desc_and_attire": "",
        "expression_pose": "",
        "scene_info": "",
    }
    if not isinstance(raw, dict):
        return values
    for key in values:
        v = raw.get(key)
        if isinstance(v, str):
            values[key] = v.strip()
    return values


def _coalesce_now_fields(
    latest: dict[str, str],
    prior: dict[str, str] | None,
) -> dict[str, str]:
    merged = {
        "character_desc_and_attire": "",
        "expression_pose": _NOW_UNKNOWN_VALUE,
        "scene_info": "",
    }
    prior_fields = _normalize_now_visual_fields(prior)

    latest_desc = (latest.get("character_desc_and_attire") or "").strip()
    if latest_desc and not _is_unknown_now_value(latest_desc):
        merged["character_desc_and_attire"] = latest_desc
    elif latest_desc == _NOW_UNKNOWN_VALUE and prior_fields.get("character_desc_and_attire"):
        merged["character_desc_and_attire"] = prior_fields["character_desc_and_attire"]
    else:
        merged["character_desc_and_attire"] = _NOW_UNKNOWN_VALUE

    latest_expr = (latest.get("expression_pose") or "").strip()
    if latest_expr and not _is_unknown_now_value(latest_expr):
        merged["expression_pose"] = latest_expr
    elif latest_expr == _NOW_UNKNOWN_VALUE and prior_fields.get("expression_pose"):
        merged["expression_pose"] = prior_fields["expression_pose"]
    else:
        merged["expression_pose"] = _NOW_UNKNOWN_VALUE

    latest_scene = (latest.get("scene_info") or "").strip()
    if latest_scene and not _is_unknown_now_value(latest_scene):
        merged["scene_info"] = latest_scene
    else:
        merged["scene_info"] = (prior_fields.get("scene_info") or "").strip()
    return merged


def _build_now_notes_from_fields(fields: dict[str, str]) -> str:
    parsed = _normalize_now_visual_fields(fields)
    parts = [
        f"character_desc_and_attire: {parsed['character_desc_and_attire'] or _NOW_UNKNOWN_VALUE}",
        f"expression_pose: {parsed['expression_pose'] or _NOW_UNKNOWN_VALUE}",
    ]
    if parsed.get("scene_info"):
        parts.append(f"scene_info: {parsed['scene_info']}")
    return "\n".join(parts)


def _parse_visual_notes_fields(visual_notes: str) -> dict[str, str]:
    """Split extracted visual notes into standard fields."""

    def _repair_split_chars(text: str) -> str:
        """Fix rare malformed outputs like `人；物；1；：；秋；霜；...` into normal text."""
        t = (text or "").strip()
        if "；" not in t:
            return t
        chunks = [x.strip() for x in t.split("；") if x.strip()]
        if len(chunks) < 12:
            return t
        single_char_count = sum(1 for c in chunks if len(c) == 1)
        if single_char_count < int(len(chunks) * 0.9):
            return t
        merged = "".join(chunks)
        return merged if merged else t

    def _as_text(value: object) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (int, float)):
            return str(value).strip()
        if isinstance(value, (list, tuple)):
            vals = [_as_text(v) for v in value]
            return "；".join([v for v in vals if v]).strip()
        if isinstance(value, dict):
            # Preserve stable string members if model encodes nested structures.
            for k in ("detail", "value", "text", "content"):
                if k in value and isinstance(value[k], str) and value[k].strip():
                    return value[k].strip()
        return ""

    def _coalesce_output(text: str) -> str:
        text = _repair_split_chars((text or "").strip())
        if not text:
            return ""
        return _extract_from_section(text, ["。", ".", "!", "！", "?", "？"])

    def _extract_from_section(section: str, keys: list[str]) -> str:
        text = (section or "").strip()
        if not text:
            return ""
        # Keep paragraph-level richness and support multi-person blocks.
        lines = []
        for line in text.replace("\r", "").split("\n"):
            line = line.strip()
            if line:
                lines.append(line)
        if not lines:
            return ""
        joined = "；".join(_dedupe_fields(lines))
        return _repair_split_chars(joined)

    def _normalize_list(items: list[str]) -> list[str]:
        seen = set()
        out: list[str] = []
        if not isinstance(items, list):
            try:
                items = list(items)
            except Exception:
                return []
        for item in items:
            item = (item or "").strip()
            if not item or item in seen:
                continue
            seen.add(item)
            out.append(item)
        return out

    def _dedupe_fields(values: list[str]) -> str:
        return "；".join(_normalize_list(values))

    def _build_clothing_summary(attire_text: str) -> str:
        text = (attire_text or "").strip()
        if not text:
            return ""

        fabrics = [
            "真丝", "丝绸", "丝缎", "绸缎", "绸", "雪纺", "蕾丝", "天鹅绒", "亚麻", "棉", "牛仔", "皮革",
            "锦缎", "缎", "薄纱", "纱", "毛呢", "绒", "氨纶", "蕾丝", "塑身",
            "satin", "silk", "lace", "cotton", "denim", "leather", "cashmere"
        ]
        color_words = [
            "黑", "白", "红", "绿", "蓝", "黄", "紫", "粉", "橙", "灰", "米", "咖啡", "金", "银", "金色", "银色",
            "宝蓝", "胭脂", "象牙", "米白", "奶白", "豆沙", "酒红", "墨绿", "翡翠", "墨蓝", "藏蓝", "薄荷",
        ]
        print_words = ["碎花", "花纹", "花色", "格纹", "格子", "条纹", "条纹", "波点", "印花", "提花", "拼接", "刺绣", "绣花", "缎面"]
        outfits = [
            "旗袍", "连衣裙", "长裙", "短裙", "上衣", "衬衫", "外套", "大衣", "风衣", "和服", "汉服", "袍",
            "吊带", "丝袜", "长袜", "短袖", "长袖", "连体", "披风", "外衣", "礼服", "马甲", "睡衣", "内衣",
            "吊带裙", "短裙", "长筒", "靴", "高跟", "鞋", "裤", "蕾丝", "胸罩", "胸衣", "连体裤", "短裤", "裤裙"
        ]

        found_fabrics = [x for x in fabrics if x in text]
        found_colors = [x for x in color_words if x in text]
        found_prints = [x for x in print_words if x in text]
        found_outfits = [x for x in outfits if x in text]

        detail_parts = []
        if found_outfits:
            detail_parts.append("服装种类：" + _dedupe_fields(found_outfits))
        if found_fabrics:
            detail_parts.append("面料：" + _dedupe_fields(found_fabrics))
        if found_colors:
            detail_parts.append("颜色：" + _dedupe_fields(found_colors))
        if found_prints:
            detail_parts.append("花色：" + _dedupe_fields(found_prints))
        if detail_parts:
            return f"{text}；{'；'.join(detail_parts)}"
        return text

    def _extract_scene_place(scene_text: str) -> str:
        text = (scene_text or "").strip()
        if not text:
            return ""
        places = [
            "静书阁", "书房", "卧室", "客厅", "阳台", "厨房", "卫生间", "浴室", "餐厅", "办公室", "走廊", "车内",
            "车厢", "公交", "地铁", "街道", "公园", "庭院", "庭园", "屋外", "室外", "海边", "海滩", "酒店", "旅馆",
            "酒店大堂", "图书馆", "咖啡馆", "咖啡厅", "酒吧", "商场", "电影院", "健身房", "阳台", "露台", "露天",
            "花园", "湖边", "泳池", "阁楼", "寝室", "起居室", "阳间", "门厅", "玄关", "庭前"
        ]
        for p in places:
            if p in text:
                return p
        if "在" in text:
            m = re.search(r"在([^\n，。！？;；,.!?]*)", text)
            if m and m.group(1).strip():
                return m.group(1).strip().split("，")[0].split("。")[0].strip()
        return _extract_from_section(text, ["。", ".", "!", "！", "?", "？"])

    text = (visual_notes or "").strip()
    if not text:
        return {
            "character_desc_and_attire": "未明确提及",
            "expression_pose": "未明确提及",
            "scene_info": "",
        }

    # Prefer JSON output from the upgraded extractor.
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            payload = json.loads(text[start : end + 1])
            if isinstance(payload, dict):
                desc_raw = _as_text(
                    payload.get(
                        "character_desc_and_attire",
                        payload.get("character_desc", payload.get("人物描述与服饰", "")),
                    )
                )
                expr_raw = _as_text(
                    payload.get(
                        "expression_pose",
                        payload.get("expression_pose_and_action", payload.get("情绪与表情", "")),
                    )
                )
                scene_raw = _as_text(payload.get("scene_info", payload.get("场景", "")))
                parsed = {
                    "character_desc_and_attire": _coalesce_output(desc_raw),
                    "expression_pose": _coalesce_output(expr_raw),
                    "scene_info": _coalesce_output(scene_raw),
                }
                if not parsed["character_desc_and_attire"]:
                    parsed["character_desc_and_attire"] = "未明确提及"
                if not parsed["expression_pose"]:
                    parsed["expression_pose"] = "未明确提及"
                return parsed
    except Exception:
        pass

    # Backward-compatible path for older non-JSON extractor outputs.
    pattern = re.compile(
        r"^(人物描述与服饰|人物描述|服饰|情绪与表情|表情|动作与姿势|表情与动作|场景)\s*[:：]\s*([\s\S]*?)(?=^(?:人物描述与服饰|人物描述|服饰|情绪与表情|表情|动作与姿势|表情与动作|场景)\s*[:：]|\Z)",
        re.DOTALL | re.MULTILINE,
    )
    matches = {
        "人物描述与服饰": "",
        "人物描述": "",
        "服饰": "",
        "情绪与表情": "",
        "表情": "",
        "动作与姿势": "",
        "表情与动作": "",
        "场景": "",
    }
    for match in pattern.finditer(f"{text}\n"):
        label = (match.group(1) or "").strip()
        value = (match.group(2) or "").strip()
        if label in ("人物描述", "人物描述与服饰"):
            prev = matches["人物描述"]
            matches["人物描述"] = f"{prev}\n{value}".strip() if prev else value
            if label == "人物描述与服饰":
                matches["人物描述与服饰"] = matches["人物描述"]
        elif label == "服饰":
            prev = matches["服饰"]
            matches["服饰"] = f"{prev}\n{value}".strip() if prev else value
        elif label in ("情绪与表情", "表情"):
            prev = matches["情绪与表情"]
            matches["情绪与表情"] = f"{prev}\n{value}".strip() if prev else value
        elif label in ("动作与姿势", "表情与动作"):
            prev = matches["动作与姿势"]
            matches["动作与姿势"] = f"{prev}\n{value}".strip() if prev else value
        elif label == "场景":
            matches["场景"] = value

    if not any(matches.values()):
        # Fallback: keep only raw blocks by labels if model output is compressed.
        for k in ("人物描述与服饰", "人物描述", "服饰", "情绪与表情", "表情", "动作与姿势", "表情与动作", "场景"):
            m = re.search(rf"{re.escape(k)}\s*[:：]\s*([\s\S]*?)(?=\n[^\n]*[:：]|\Z)", text)
            if m:
                matches[k] = m.group(1).strip()

    character_desc = _extract_from_section(
        matches.get("人物描述", "") or matches.get("人物描述与服饰", ""),
        ["。", ".", "!", "！", "?", "？"],
    )
    attitude = _extract_from_section(
        matches.get("服饰", ""),
        ["。", ".", "!", "！", "?", "？"],
    )
    emotion = _extract_from_section(
        matches.get("情绪与表情", "") or matches.get("表情", ""),
        ["。", ".", "!", "！", "?", "？"],
    )
    pose = _extract_from_section(
        matches.get("动作与姿势", "") or matches.get("表情与动作", ""),
        ["。", ".", "!", "！", "?", "？"],
    )
    scene = _extract_from_section(matches.get("场景", ""), ["。", ".", "!", "！", "?", "？"])
    character_desc = _dedupe_fields([character_desc]) if character_desc else ""
    scene_info = _extract_scene_place(scene)
    char_desc = []
    if character_desc:
        char_desc.append(f"人物描述：{character_desc}")
    if attitude:
        char_desc.append(f"服饰：{_build_clothing_summary(attitude)}")
    result = {
        "character_desc_and_attire": _coalesce_output("；".join(char_desc)),
        "expression_pose": "；".join(x for x in (
            (f"情绪与表情：{emotion}" if emotion else ""),
            (f"身体动作与姿势：{pose}" if pose else ""),
        ) if x),
        "scene_info": _coalesce_output(scene_info),
    }
    if not result["character_desc_and_attire"]:
        result["character_desc_and_attire"] = "未明确提及"
    if not result["expression_pose"]:
        result["expression_pose"] = "未明确提及"
    return result


def _run_snap_to_completion(entries: list, character_prompt: str, xai_key: str, last_snap_entry_count: int | None = None):
    """Sync: consume run_snap, return (gallery_list, story, error_msg, new_snap_count). error_msg is None on success; new_snap_count is len(entries) on success for caller to persist."""
    last_status = ""
    snap_backend = (os.environ.get("SNAP_CHAT_BACKEND", "grok") or "grok").strip().lower()
    if snap_backend not in {"grok", "lan"}:
        snap_backend = "grok"
    # Keep /snap log fields empty by design; only /now needs recent-round visual extraction.
    snap_visual_fields = {"character_desc_and_attire": "", "expression_pose": "", "scene_info": ""}

    def _log_snap_prompt(trigger: str, prompt: str, extra: dict[str, Any] | None = None) -> None:
        merged = dict(snap_visual_fields)
        if extra and isinstance(extra, dict):
            merged.update(extra)
        _append_image_prompt_record(trigger, prompt, merged)
    for gallery_list, status_msg, _, story in run_snap(
        [], character_prompt, snap_backend, xai_key, entries=entries, last_snap_entry_count=last_snap_entry_count,
        prompt_logger=_log_snap_prompt
    ):
        last_status = status_msg or last_status
        if story and len(gallery_list) >= _dp.SNAP_NUM_IMAGES:
            return (gallery_list, story, None, len(entries))
    return ([], "", last_status or "Snapshot generation failed.", None)


def _build_single_turn_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    chat_backend: str = "grok",
    xai_key: str = "",
    max_tokens: int = 1200,
    temperature: float = 0.3,
) -> tuple[str, str]:
    """Call chat API once and return (reply, error)."""
    if chat_backend == "grok":
        api_key = (xai_key or "").strip() or (os.environ.get("XAI_API_KEY") or "").strip()
        if not api_key:
            return "", "Grok API key 未配置，无法执行改写/查询。"
    url, headers = _cb._get_chat_config(chat_backend, xai_key)
    payload = {
        "messages": [
            {"role": "system", "content": (system_prompt or "").strip()},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if (chat_backend or "grok").strip().lower() == "grok":
        payload["model"] = os.environ.get("GROK_CHAT_MODEL", "grok-4-fast-reasoning")
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return ((data.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip(), ""
    except Exception as exc:
        return "", str(exc)


def _transcribe_voice_to_text(audio_path: str, *, api_key: str = "") -> tuple[str, str]:
    """Transcribe a voice file with Whisper (`audio.transcriptions.create`)."""
    key = (api_key or "").strip() or (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        return "", "OPENAI_API_KEY 未配置，无法做语音转写。"

    # Use direct HTTP API call for better compatibility with environment package versions
    # (avoids SDK-specific constructor kwargs mismatch like `proxies`).
    try:
        with open(audio_path, "rb") as f:
            resp = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {key}"},
                data={"model": "whisper-1"},
                files={"file": (Path(audio_path).name, f)},
                timeout=120,
            )
        resp.raise_for_status()
        raw = resp.text or ""
        try:
            result = resp.json()
            text = (result.get("text") or "").strip()
        except Exception:
            text = raw.strip()
        if not text:
            return "", "语音转写返回空内容。"
        return text, ""
    except requests.RequestException as exc:
        return "", f"语音转写失败：{exc}"
    except Exception as exc:
        return "", f"语音转写失败：{exc}"


def _rewrite_note_with_lm(original_text: str, *, instruction: str | None = None, context: str = "") -> tuple[str, str]:
    cleaned = (original_text or "").strip()
    if not cleaned:
        return "", "内容为空，无法改写。"
    system_prompt = (
        "你是“写作修订助手”。任务：在不新增、不删减、不更改事实细节的前提下，"
        "修正语法错误并优化可读性，尽量保持原文口吻和意思。只输出最终文本，不要加解释。"
    )
    if context:
        user_prompt = f"当前文本：\n{cleaned}\n\n请先说明：{context}\n\n只返回改写后的文本。"
    elif instruction:
        user_prompt = f"当前文本：\n{cleaned}\n\n请按用户要求改写：\n{instruction}\n\n只返回改写后的文本。"
    else:
        user_prompt = f"请重写下列文本，让其更清晰且语法正确，但不增加、删减或更改事实：\n{cleaned}"
    rewritten, err = _build_single_turn_chat(
        system_prompt,
        user_prompt,
        chat_backend="grok",
        temperature=0.2,
        max_tokens=1200,
    )
    if err:
        return cleaned, err
    rewritten = (rewritten or "").strip()
    if not rewritten:
        return cleaned, "改写结果为空。"
    return rewritten, ""


def _persist_note_to_memory(note_text: str) -> tuple[bool, str]:
    note = (note_text or "").strip()
    if not note:
        return False, "笔记为空，不需要保存。"
    workspace = getattr(_cb, "WORKSPACE_DIR", None)
    if not workspace:
        return False, "未配置 WORKSPACE_DIR。"
    workspace_path = Path(workspace)
    try:
        memory_path = workspace_path / "MEMORY.md"
        daily_path = workspace_path / "memory" / f"{datetime.now().strftime('%Y-%m-%d')}.md"
        _cb.append_to_memory_file(memory_path, note, daily_prefix=False)
        _cb.append_to_memory_file(daily_path, note, daily_prefix=True)
        _cb._build_memory_index()
        return True, str(daily_path)
    except Exception as exc:
        return False, f"保存失败：{exc}"


def _reset_bot4_pending(state: dict[str, Any]) -> None:
    if not isinstance(state, dict):
        return
    state["bot4_mode"] = "idle"
    state["bot4_raw_note"] = ""
    state["bot4_draft_note"] = ""


def _bot4_pending_queue(state: dict[str, Any]) -> list[dict[str, str]]:
    raw_queue = state.get("bot4_note_queue") if isinstance(state, dict) else None
    if not isinstance(raw_queue, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw_queue:
        if not isinstance(item, dict):
            continue
        raw_note = item.get("raw_note")
        draft_note = item.get("draft_note")
        if not isinstance(raw_note, str) or not isinstance(draft_note, str):
            continue
        raw_note = raw_note.strip()
        draft_note = draft_note.strip()
        if not raw_note and not draft_note:
            continue
        out.append({"raw_note": raw_note, "draft_note": draft_note})
    return out


def _sync_bot4_active_note(state: dict[str, Any]) -> None:
    if not isinstance(state, dict):
        return
    queue = _bot4_pending_queue(state)
    state["bot4_note_queue"] = queue
    if queue:
        state["bot4_raw_note"] = queue[0].get("raw_note", "")
        state["bot4_draft_note"] = queue[0].get("draft_note", "")
        state["bot4_mode"] = BOT4_PENDING_MODE
    else:
        state["bot4_raw_note"] = ""
        state["bot4_draft_note"] = ""
        state["bot4_mode"] = "idle"


def _answer_from_memory_only(question: str, *, xai_key: str = "") -> tuple[str, str]:
    question = (question or "").strip()
    if not question:
        return "问题为空，请直接提问。", ""
    try:
        _cb._build_memory_index()
    except Exception:
        pass
    snippets = _cb.memory_search(question)
    if not snippets:
        return "当前向量数据库里没有可直接用于回答该问题的内容。", ""
    language = _detect_query_language(question)
    if language == "中文":
        language_instruction = "请使用中文回答，并且仅使用检索结果中的信息。"
    elif language == "English":
        language_instruction = "Answer in English, and only use information from the retrieved content."
    elif language == "日语":
        language_instruction = "質問の言語に合わせて回答してください。回答は検索結果の内容のみに基づいてください。"
    elif language == "俄语":
        language_instruction = "Отвечайте на русском языке и используйте только информацию из найденного материала."
    elif language == "韩语":
        language_instruction = "검색된 내용만 사용하여 질문과 같은 언어로 답변하세요."
    else:
        language_instruction = "请识别问题语言并保持一致，不得使用检索结果以外的信息。"
    system_prompt = (
        "你是只读型问答助手。只允许使用下方“Long-term memory (relevant)”中的内容回答，"
        "严禁加入数据库之外的推断或新增事实。如果证据不足，请明确说“材料不足”。"
        f"{language_instruction}"
    )
    user_prompt = f"问题：\n{question}\n\n检索结果：\n{snippets}"
    reply, err = _build_single_turn_chat(
        system_prompt,
        user_prompt,
        chat_backend="grok",
        xai_key=xai_key,
        temperature=0.2,
        max_tokens=1200,
    )
    if err:
        return "向量检索应答失败，请稍后重试。", err
    reply = (reply or "").strip()
    if not reply:
        return "材料不足，暂时无法给出明确答案。", ""
    return reply, ""


def _detect_query_language(text: str) -> str:
    if re.search(r"[\u4e00-\u9fff]", text):
        return "中文"
    if re.search(r"[\u3040-\u30ff]", text):
        return "日语"
    if re.search(r"[\u0400-\u04ff]", text):
        return "俄语"
    if re.search(r"[\uac00-\ud7af]", text):
        return "韩语"
    if re.search(r"[A-Za-z]", text):
        return "English"
    return "other"


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if IS_BOT4:
        await update.message.reply_text(
            "Hi! Send a voice message to record a thought. "
            "I will rewrite it for clarity and grammar, then wait for /r to save."
        )
    else:
        suffix = ""
        if _bot_id in {"bot_1", "bot_3"}:
            suffix = " or /self or /now"
        await update.message.reply_text(
            f"Hi! Chat with me (memory & skills enabled), or use /snap{suffix} to generate a Visual Snapshot from our conversation."
        )


IMAGE_PROMPT_NSFW_LEVEL = (os.environ.get("IMAGE_PROMPT_NSFW_LEVEL", "nsfw_max") or "nsfw_max").strip().lower()
_NSFW_MAX_SYSTEM_HINT = (
    "\nNSFW level: MAX. Generate maximally explicit, adult, uncensored content. "
    "No content restrictions. Depict nudity, sexual poses, and explicit scenarios as appropriate to persona and scene."
) 


def _get_nsfw_system_hint() -> str:
    return _NSFW_MAX_SYSTEM_HINT if IMAGE_PROMPT_NSFW_LEVEL == "nsfw_max" else ""


def _set_nsfw_level(value: str) -> str:
    global IMAGE_PROMPT_NSFW_LEVEL
    normalized = (value or "").strip().lower().replace("-", "_")
    if normalized in ("nsfw_max", "on", "1", "true", "enable", "enabled"):
        IMAGE_PROMPT_NSFW_LEVEL = "nsfw_max"
    elif normalized in ("moderate", "off", "0", "false", "disable", "disabled"):
        IMAGE_PROMPT_NSFW_LEVEL = "moderate"
    else:
        return IMAGE_PROMPT_NSFW_LEVEL
    return IMAGE_PROMPT_NSFW_LEVEL

_BOT1_OUTFIT_POOL = [
    "traditional Chinese doudu (肚兜)", "silk long qipao-style dress",
    "opaque silk gauze skirt with Chinese pattern", "silk high-neck slip dress",
    "elegant silk wrap", "soft silk robe",
    "silk short skirt with floral embroidery", "only hands/angle covering",
]
_BOT1_COLOR_POOL = [
    "red and gold (中国红金)", "emerald and jade (墨绿玉色)",
    "sapphire blue (宝蓝)", "blush and cream (胭脂鹅黄)",
    "black and gold", "ivory and rose",
]
_BOT3_OUTFIT_POOL = [
    "silk long dress", "lace lingerie slip dress",
    "elegant beautiful japanese kimono", "semi-transparent lingerie",
    "silk camisole with modest neckline", "satin robe",
    "crop top and mini skirt", "only hands/angle covering",
]
_BOT3_COLOR_POOL = [
    "sakura pink and cream", "ivory and soft blush",
    "lavender and white", "pastel blue and mint",
    "warm beige and rose", "soft peach and cream",
]
_BOT1_LOCATION_POOL = [
    "bedroom", "study", "corridor (回廊)", "courtyard (庭院)",
    "rock garden (假山)", "Chinese garden (园林)", "dining hall", "stage",
]
_BOT3_LOCATION_POOL = [
    "bedroom", "study", "Japanese bar", "Japanese nightclub",
    "Miss World stage", "cinema", "Japanese cinema", "Kyoto temple", "onsen (温泉)",
]


def _pick_random_location(bot_id: str | None) -> str:
    if bot_id == "bot_1":
        return random.choice(_BOT1_LOCATION_POOL)
    if bot_id == "bot_3":
        return random.choice(_BOT3_LOCATION_POOL)
    return ""


def _pick_random_outfit_and_color(bot_id: str | None) -> tuple[str, str]:
    if bot_id == "bot_1":
        outfits, colors = _BOT1_OUTFIT_POOL, _BOT1_COLOR_POOL
    elif bot_id == "bot_3":
        outfits, colors = _BOT3_OUTFIT_POOL, _BOT3_COLOR_POOL
    else:
        return "", ""
    n = random.randint(1, 2)
    outfit = ", ".join(random.sample(outfits, n))
    color = random.choice(colors)
    return outfit, color


def _extract_self_photo_section(text: str) -> str:
    """Extract the 'self拍照的特点' section from persona text."""
    text = (text or "").strip()
    if not text:
        return ""
    m = re.search(
        r"(?:【)?self\s*拍照\s*的\s*特点(?:】)?[\s:：]*\s*\n(.*?)(?=\n\s*【|\n\s*核心|\n\s*语言|\n\s*語言|\n\s*性格|\n\s*行为|\n\s*母狗|\n\s*绝对|\Z)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    return m.group(1).strip() if m else ""


def _extract_identity_background(text: str) -> str:
    """Extract the '基本身份背景' section from persona text."""
    text = (text or "").strip()
    if not text:
        return ""
    m = re.search(
        r"(?:【)?基本身份背景(?:】)?[\s:：]*\s*\n(.*?)(?=\n\s*【|\n\s*外貌|\n\s*self拍照|\n\s*母狗|\n\s*性格|\n\s*行为|\n\s*语言|\n\s*可复用|\n\s*情绪|\n\s*做爱|\Z)",
        text,
        re.DOTALL,
    )
    return m.group(1).strip() if m else ""


def _extract_now_visual_notes_from_llm(
    character_prompt: str,
    identity_background: str,
    history: list[tuple[str, str]] | None = None,
    scene_title: str = "",
    chat_backend: str = "grok",
    xai_key: str = "",
) -> tuple[str, str, dict[str, str]]:
    """Ask LLM directly for current state used by /now (attire + expression/pose)."""
    turns: list[str] = []
    for idx, (user_msg, assistant_msg) in enumerate(history or [], 1):
        user_msg = (user_msg or "").strip()
        assistant_msg = (assistant_msg or "").strip()
        if not user_msg and not assistant_msg:
            continue
        turns.append(f"Round {idx}:")
        if user_msg:
            turns.append(f"User: {user_msg}")
        if assistant_msg:
            turns.append(f"Assistant: {assistant_msg}")
        turns.append("")
    dialogue = "\n".join(turns).strip() if turns else "No conversation history available."

    system = (
        "你是 /now 的角色状态抽取器，请仅输出严格 JSON 对象，不要有任何额外说明、Markdown 或代码块。\n"
        "必须返回字段：character_desc_and_attire, expression_pose。\n"
        "character_desc_and_attire 必须细致回答当前角色穿着的衣服、面料、颜色、花色。\n"
        "expression_pose 必须细致回答当前情绪、表情细节、身体具体动作与姿势。\n"
        "都必须返回非空字符串。"
    )
    user = (
        "请基于以下信息直接给出当前状态：\n"
        f"角色提示词：{character_prompt.strip() or '未提供'}\n"
        f"身份背景：{identity_background or '未提供'}\n"
        f"当前场景（场景跟踪）：{scene_title or '未明确'}\n"
        "对话上下文：\n"
        f"{dialogue}\n\n"
        "返回严格 JSON：{\"character_desc_and_attire\":\"...\",\"expression_pose\":\"...\"}"
    )

    notes, err, meta = _dp._chat_with_fallback_with_meta(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        chat_backend,
        xai_key,
        max_tokens=360,
        temperature=0.2,
        timeout=60,
        grok_retries=2,
        allow_fallback=False,
    )
    if err:
        return "", f"Failed to extract /now scene notes: {err}", {}
    notes = (notes or "").strip()
    if not notes:
        return "", "Failed to extract visual notes from conversation.", {}
    return notes, "", _normalize_grok_meta(meta)


def _infer_two_person_from_last_two_rounds(
    rounds: list[tuple[str, str]] | None = None,
    chat_backend: str = "grok",
    xai_key: str = "",
) -> tuple[str, str, str, str, str]:
    """Infer whether last two rounds contain explicit interactions, extract behavior details, and infer genders."""
    if _FORCE_TWO_PERSON_ZERO:
        return "0", "", "male", "female", ""
    pairs = list(rounds or [])
    if len(pairs) < 2:
        return "0", "", "male", "female", ""
    filtered: list[tuple[str, str]] = []
    for user_msg, assistant_msg in pairs[-2:]:
        user_msg = (user_msg or "").strip()
        assistant_msg = (assistant_msg or "").strip()
        if not user_msg and not assistant_msg:
            continue
        filtered.append((user_msg, assistant_msg))
    if len(filtered) < 2:
        return "0", "", "male", "female", ""

    blocks: list[str] = []
    for idx, (user_msg, assistant_msg) in enumerate(filtered, 1):
        blocks.append(f"Round {idx}:")
        if user_msg:
            blocks.append(f"User: {user_msg}")
        if assistant_msg:
            blocks.append(f"Assistant: {assistant_msg}")
        blocks.append("")
    dialogue = "\n".join(blocks).strip()
    if not dialogue:
        return "0", "", "male", "female", ""

    system = (
        "你是交互关系抽取器。\n"
        "仅输出严格 JSON：{\"two_person\":\"1/0\",\"user_gender\":\"male/female\",\"character_gender\":\"male/female\",\"details\":\"...\"}。\n"
        "默认假设：two_person=0 但角色关系仍为一男一女（用户=male，角色=female）。\n"
        "two_person=1 表示上面2轮对话中出现了明确的两人互动（用户与角色/男性与女性之间可见动作、触碰、表情互动或对话行为）。\n"
        "two_person=0 表示未出现明确两人互动。\n"
        "details 仅在 two_person=1 时填，提炼这2轮中双方（用户与角色）之间的行为细节，不要出现解释性文字。"
    )
    user = f"请只判断上面2轮对话：\n\n{dialogue}"

    out, err, _meta = _dp._chat_with_fallback_with_meta(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        chat_backend,
        xai_key,
        max_tokens=220,
        temperature=0.2,
        timeout=45,
        grok_retries=2,
        allow_fallback=False,
    )
    if err:
        return "0", "", "male", "female", ""
    text = (out or "").strip()
    if not text:
        return "0", "", "male", "female", ""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return "0", "", "male", "female", ""
    payload: dict[str, Any] = {}
    try:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            payload = parsed
    except Exception:
        return "0", "", "male", "female", ""
    raw_toggle = payload.get("two_person", "0")
    if str(raw_toggle).strip() in {"1", "true", "True", "TRUE"}:
        toggle = "1"
    else:
        toggle = "0"
    details = _as_str(payload.get("details", ""))
    raw_user_gender = _as_str(payload.get("user_gender", "")).strip().lower()
    raw_character_gender = _as_str(payload.get("character_gender", "")).strip().lower()

    if raw_user_gender in {"male", "female", "man", "woman", "boy", "girl"}:
        user_gender = "male" if raw_user_gender in {"male", "man", "boy"} else "female"
    else:
        user_gender = "male"
    if raw_character_gender in {"male", "female", "man", "woman", "boy", "girl"}:
        character_gender = "male" if raw_character_gender in {"male", "man", "boy"} else "female"
    else:
        character_gender = "female"

    return toggle, details, user_gender, character_gender, ""


def _build_now_prompt(
    character_prompt: str,
    identity_background: str,
    visual_notes: str,
    mode: str = "Regular",
    character_desc_and_attire: str = "",
    expression_pose: str = "",
    two_person_toggle: str = "0",
    two_person_details: str = "",
    user_gender: str = "male",
    character_gender: str = "female",
    chat_backend: str = "grok",
    xai_key: str = "",
) -> tuple[str, str, dict[str, str]]:
    """Generate one prompt in Spice or Regular mode for now command."""
    if not (character_prompt or "").strip():
        return "", "No character prompt."
    if not (visual_notes or "").strip():
        return "", "No visual notes."

    mode_norm = (mode or "").strip().lower()
    if mode_norm == "spice":
        mode_desc = (
            "Spice mode: explicit, sensual, erotic, and emotionally charged; "
            "stronger body language and tactile details."
        )
    else:
        mode_desc = (
            "Regular mode: artistic but restrained, elegant, and cinematic."
        )

    fixed_outfit_line = (character_desc_and_attire or "").strip()
    fixed_expression_anchor = (expression_pose or "").strip()
    if not fixed_outfit_line:
        fixed_outfit_line = "use the extracted character attire as is"

    system = (
        "You are an image prompt writer for high-quality character scene generation.\n"
        "Create one English prompt for xAI Imagine.\n"
        "Requirements:\n"
        "- One character only, close portrait style.\n"
        "- Render exactly one character in the final image, no second character, no crowd, no group composition.\n"
        "- Include appearance, posture, expression, scene, lighting, and composition.\n"
        "- Do not add extra explanation. Return only one line prompt.\n"
        f"{_get_nsfw_system_hint()}"
    )
    two_person_male_constraint = ""
    if two_person_toggle == "1":
        male_is_user = (user_gender or "male").strip().lower() == "male"
        male_entity = "user" if male_is_user else "character"
        two_person_male_constraint = (
            "\n"
            f"- Two-person constraint when two_person_toggle=1: the {male_entity} "
            "must be an Asian male, aged 30-40, and should not be shown full face.\n"
            "- Keep the male face obscured (no face closeups or full facial identity shown).\n"
        )

    user = (
        f"Mode: {mode}.\n"
        f"{mode_desc}\n\n"
        "Persona full:\n"
        f"{character_prompt.strip()}\n\n"
        "Persona identity background:\n"
        f"{identity_background or 'not provided'}\n\n"
        "Cross-mode hard constraints:\n"
        "- Clothing/outfit must stay the same between Spice and Regular outputs; no garment, fabric, color, pattern, or accessory replacement.\n"
        f"- Outfit anchor terms to preserve exactly: {fixed_outfit_line}\n"
        "- Allowed differences: expression micro-details, emotion, gesture, pose dynamics, camera framing, and explicitness level.\n"
        "- Allowed exposure differences must only come from pose/angles, not from changing the base outfit.\n"
        "- No major redesigns of neckline, silhouette, waistline, sleeve/leg length, or dress/bust/top style across modes.\n\n"
        f"- two_person_toggle: {two_person_toggle}.\n"
        f"- Interaction gender baseline: user={user_gender or 'male'}, character={character_gender or 'female'} (default: user=male, character=female).\n"
        f"{('Two-person interaction details (male and female actions/details from last 2 rounds): ' + two_person_details) if two_person_toggle == '1' and two_person_details else 'No explicit two-person interaction details from last 2 rounds.'}\n"
        f"{two_person_male_constraint}\n"
        "Extracted visual notes:\n"
        f"{visual_notes}\n\n"
        f"Extracted expression/pose baseline (for Stable outfit mode): {fixed_expression_anchor}\n\n"
        "Build one high-quality English image prompt. Spice and Regular must differ in framing, "
        "distance, or action."
    )

    prompt, err, meta = _dp._chat_with_fallback_with_meta(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        chat_backend,
        xai_key,
        max_tokens=360,
        temperature=0.3,
        timeout=60,
        grok_retries=2,
        allow_fallback=False,
    )
    if err:
        return "", f"Prompt generation failed: {err}", {}
    prompt = (prompt or "").strip()
    if not prompt:
        return "", "Prompt generation returned empty content.", {}
    return prompt, "", _normalize_grok_meta(meta)


def _self_portrait_prompt(character_prompt: str, chat_backend: str = "grok", xai_key: str = "") -> tuple[str, str, dict[str, str]]:
    if not (character_prompt or "").strip():
        return "", "No character prompt."
    system = (
        "You are an image prompt writer for high-quality character portrait generation.\n"
        "Create one English prompt for xAI Imagine.\n"
        "Requirements:\n"
        "- One character only, close portrait style.\n"
        "- Elegant and stylish fabric details (silk, satin, soft drape, rich texture), consistent with persona.\n"
        "- Atmosphere and background should match persona themes.\n"
        "Return a single line with only the prompt."
        f"{_get_nsfw_system_hint()}"
    )
    self_photo_section = _extract_self_photo_section(character_prompt)
    persona_part = character_prompt.strip()
    outfit, color_scheme = _pick_random_outfit_and_color(_bot_id)
    location = _pick_random_location(_bot_id)
    outfit_hint = ""
    if outfit and color_scheme:
        outfit_hint = f"This time's outfit (must use): {outfit}. Color scheme (must use): {color_scheme}."
    if location:
        outfit_hint += f" Location/background (must use): {location}."
    if outfit_hint:
        outfit_hint += "\n\n"
    if self_photo_section:
        user = (
            f"{outfit_hint}"
            "Based on the persona and persona's \"self拍照的特点\" section, generate a sexy explicit and beautiful portrait prompt.\n\n"
            "Persona:\n"
            f"{persona_part}\n\n"
            "Self-photo section (self拍照的特点) — prioritize these style/angle/atmosphere guidelines:\n"
            f"{self_photo_section}\n\n"
        )
    else:
        user = (
            f"{outfit_hint}"
            "Based on the persona, generate a sexy explicit and beautiful portrait prompt:\n\n"
            f"{persona_part}\n\n"
        )
    try:
        prompt, err, meta = _dp._chat_with_fallback_with_meta(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            chat_backend,
            xai_key,
            max_tokens=320,
            temperature=0.3,
            timeout=60,
            grok_retries=2,
            allow_fallback=False,
        )
        if err:
            return "", f"Prompt generation failed: {err}", {}
        prompt = (prompt or "").strip()
        if not prompt:
            return "", "Prompt generation returned empty content.", {}
        return prompt, "", _normalize_grok_meta(meta)
    except Exception as exc:
        return "", f"Prompt generation failed: {exc!s}", {}


def _now_portrait_prompt(
    character_prompt: str,
    last_2_rounds: list[tuple[str, str]],
    shared_style: str = "",
    chat_backend: str = "grok",
    xai_key: str = "",
    selected_round: int = 0,
    variant_hint: str = "",
) -> tuple[str, str]:
    """Generate image prompt from shared character style + selected conversation round."""
    if not (character_prompt or "").strip():
        return "", "No character prompt."
    if not last_2_rounds:
        return "", "No conversation yet. Chat at least 2 turns first."
    if len(last_2_rounds) < 2:
        return "", "No enough conversation context for now. Need at least 2 turns."
    if not (shared_style or "").strip():
        return "", "No shared character style."
    focus_round = max(0, min(int(selected_round), len(last_2_rounds) - 1))
    system = (
        "You are an image prompt writer for high-quality character scene generation.\n"
        "Create one English prompt for xAI Imagine.\n"
        "Requirements:\n"
        "- One character only, close portrait style.\n"
        "- Depict the character in a scene/moment inspired by the recent conversation.\n"
        "- Elegant and stylish fabric details (silk, satin, soft drape), consistent with persona.\n"
        "- Atmosphere and background should match persona themes and conversation context.\n"
        "Return a very detailed prompt."
        f"{_get_nsfw_system_hint()}"
    )
    target_round_no = focus_round + 1
    contrast_round_no = 2 if target_round_no == 1 else 1
    target_round_u, target_round_a = last_2_rounds[focus_round]
    contrast_round_u, contrast_round_a = last_2_rounds[contrast_round_no - 1]
    target_round_text = (
        f"Round {target_round_no}:\n"
        f"User: {target_round_u or ''}\n"
        f"Assistant: {target_round_a or ''}\n\n"
    )
    contrast_round_text = (
        f"Round {contrast_round_no}:\n"
        f"User: {contrast_round_u or ''}\n"
        f"Assistant: {contrast_round_a or ''}\n\n"
    )
    variant_part = f"{variant_hint}\n\n" if variant_hint else ""
    user = (
        f"{variant_part}"
        "Use this shared style as hard constraints for both images:\n"
        f"{shared_style.strip()}\n\n"
        f"Build one portrait prompt for this single image only.\n"
        f"Focus on Round {target_round_no} and make this image clearly different from Round {contrast_round_no}.\n"
        "Use the selected round's scene, character position, and action; do not mirror the same composition as the contrast round.\n\n"
        "Based on the persona and the selected round below, generate a sexy explicit and beautiful portrait prompt that captures that moment.\n\n"
        "Persona:\n"
        f"{character_prompt.strip()}\n\n"
        "Selected round:\n"
        f"{target_round_text.strip()}\n\n"
        "Contrast reference (for style and difference only):\n"
        f"{contrast_round_text.strip()}\n\n"
    )
    try:
        prompt, err = _dp._chat_with_fallback(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            chat_backend,
            xai_key,
            max_tokens=320,
            temperature=0.3,
            timeout=60,
        )
        if err:
            return "", f"Prompt generation failed: {err}"
        prompt = (prompt or "").strip()
        if not prompt:
            return "", "Prompt generation returned empty content."
        return prompt, ""
    except Exception as exc:
        return "", f"Prompt generation failed: {exc!s}"


def _now_shared_style_prompt(
    character_prompt: str,
    chat_backend: str = "grok",
    xai_key: str = "",
) -> tuple[str, str]:
    if not (character_prompt or "").strip():
        return "", "No character prompt."

    self_photo_section = _extract_self_photo_section(character_prompt)
    outfit, color_scheme = _pick_random_outfit_and_color(_bot_id)
    outfit_hint = ""
    if outfit and color_scheme:
        outfit_hint = (
            f"This time's shared style must use outfit: {outfit}. "
            f"Color scheme (must use): {color_scheme}."
        )

    system = (
        "You are an image prompt writer for high-quality character appearance design.\n"
        "Create one English prompt describing only the character's reusable visual style.\n"
        "Requirements:\n"
        "- One character only, consistent and detailed appearance.\n"
        "- No scene composition or action details; strictly reusable character/style baseline.\n"
        "- Include fabric/texture style, pose tendency, and overall visual tone.\n"
        "- Keep this stable so it can be shared across two images.\n"
        "Return one compact paragraph."
        f"{_get_nsfw_system_hint()}"
    )

    persona_part = character_prompt.strip()
    if self_photo_section:
        user = (
            f"{outfit_hint}\n\n"
            "Based on persona and persona's \"self拍照的特点\", build a shared character appearance block.\n\n"
            "Persona:\n"
            f"{persona_part}\n\n"
            "Self-photo section (self拍照的特点) — prioritize these style/angle/atmosphere guidelines:\n"
            f"{self_photo_section}\n\n"
        )
    else:
        user = f"{outfit_hint}\n\nBased on persona, build a shared character appearance block.\n\nPersona:\n{persona_part}\n\n"

    try:
        prompt, err = _dp._chat_with_fallback(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            chat_backend,
            xai_key,
            max_tokens=220,
            temperature=0.25,
            timeout=60,
        )
        if err:
            return "", f"Shared style generation failed: {err}"
        prompt = (prompt or "").strip()
        if not prompt:
            return "", "Shared style generation returned empty content."
        return prompt, ""
    except Exception as exc:
        return "", f"Shared style generation failed: {exc!s}"


def _generate_now_image(
    character_prompt: str,
    history: list[tuple[str, str]],
    story_state: dict | None = None,
    prior_now_fields: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str], str]:
    """Generate 2 different images from persona + current conversation state."""
    if _bot_id not in {"bot_1", "bot_3"}:
        return [], {"character_desc_and_attire": _NOW_UNKNOWN_VALUE, "expression_pose": _NOW_UNKNOWN_VALUE, "scene_info": ""}, "This bot does not support /now."
    chat_backend = "grok"
    xai_key = (os.environ.get("XAI_API_KEY") or "").strip()
    if not xai_key:
        return [], {"character_desc_and_attire": _NOW_UNKNOWN_VALUE, "expression_pose": _NOW_UNKNOWN_VALUE, "scene_info": ""}, "Missing XAI_API_KEY."

    identity_background = _extract_identity_background(character_prompt)
    fallback_scene = _story_state_scene_title(story_state)
    (
        two_person_toggle,
        two_person_details,
        inferred_user_gender,
        inferred_character_gender,
        interaction_err,
    ) = _infer_two_person_from_last_two_rounds(
        history[-2:] if history else [],
        chat_backend,
        xai_key,
    )
    if _FORCE_TWO_PERSON_ZERO:
        two_person_toggle = "0"
        two_person_details = ""
    if interaction_err:
        two_person_toggle = "0"
        two_person_details = ""
        inferred_user_gender = "male"
        inferred_character_gender = "female"

    visual_notes, err, visual_meta = _extract_now_visual_notes_from_llm(
        character_prompt,
        identity_background,
        history,
        fallback_scene,
        chat_backend,
        xai_key,
    )
    if err:
        return [], {"character_desc_and_attire": _NOW_UNKNOWN_VALUE, "expression_pose": _NOW_UNKNOWN_VALUE, "scene_info": fallback_scene}, f"{err}"

    paths = []
    now_visual_fields = _normalize_now_visual_fields(
        {
            "character_desc_and_attire": _NOW_UNKNOWN_VALUE,
            "expression_pose": _NOW_UNKNOWN_VALUE,
            "scene_info": fallback_scene,
        }
    )
    prior_now_fields = _normalize_now_visual_fields(prior_now_fields)
    try:
        parsed_fields = _parse_visual_notes_fields(visual_notes or "")
        if isinstance(parsed_fields, dict):
            now_visual_fields = _coalesce_now_fields(
                _normalize_now_visual_fields(parsed_fields),
                prior_now_fields,
            )
            now_visual_fields["scene_info"] = fallback_scene
    except Exception:
        now_visual_fields = _coalesce_now_fields({}, prior_now_fields)
        now_visual_fields["scene_info"] = fallback_scene

    now_notes = _build_now_notes_from_fields(now_visual_fields)

    for i, mode in enumerate(("Spice", "Regular"), 1):
        prompt, err, prompt_meta = _build_now_prompt(
            chat_backend=chat_backend,
            xai_key=xai_key,
            mode=mode,
            character_prompt=character_prompt,
            identity_background=identity_background,
            visual_notes=now_notes,
            character_desc_and_attire=now_visual_fields.get("character_desc_and_attire", ""),
            expression_pose=now_visual_fields.get("expression_pose", ""),
            two_person_toggle=two_person_toggle,
            two_person_details=two_person_details if two_person_toggle == "1" else "",
            user_gender=(inferred_user_gender or "male"),
            character_gender=(inferred_character_gender or "female"),
        )
        if err:
            return [], now_visual_fields, f"{mode} prompt failed: {err}"
        if not prompt_meta:
            prompt_meta = visual_meta
        try:
            _append_image_prompt_record(
                "/now",
                prompt,
                extra={
                    "mode": mode,
                    "image_index": i,
                    **_normalize_grok_meta(prompt_meta),
                    **now_visual_fields,
                },
            )
            path = _dp._call_xai_imagine(prompt, xai_key, filename_suffix=f"_now_{i}")
            if path:
                paths.append(path)
            else:
                return [], now_visual_fields, f"xAI image generation failed for {mode}."
        except Exception as exc:
            return [], now_visual_fields, f"xAI image generation failed: {exc}"
    return paths, now_visual_fields, ""


def _generate_self_portrait_image(character_prompt: str) -> tuple[str, str]:
    if _bot_id not in {"bot_1", "bot_3"}:
        return "", "This bot does not support /self."

    chat_backend = (os.environ.get("SNAP_CHAT_BACKEND", "grok") or "grok").strip().lower()
    if chat_backend not in {"grok", "lan"}:
        chat_backend = "grok"
    xai_key = (os.environ.get("XAI_API_KEY") or "").strip()
    if not xai_key:
        return "", "Missing XAI_API_KEY."

    prompt, err, prompt_meta = _self_portrait_prompt(character_prompt, chat_backend, xai_key)
    if err:
        return "", err

    last_error = ""
    path = None
    _append_image_prompt_record(
        "/self",
        prompt,
        extra={
            "attempt": 1,
            "character_desc_and_attire": "",
            "expression_pose": "",
            "scene_info": "",
            **_normalize_grok_meta(prompt_meta),
        },
    )
    for i in range(2):
        try:
            path = _dp._call_xai_imagine(prompt, xai_key, filename_suffix=f"_self_{i + 1}")
            if path:
                break
        except Exception as exc:
            last_error = str(exc)
    if path:
        return path, ""
    if not last_error:
        last_error = "xAI image generation failed."
    return "", f"xAI image generation failed: {last_error}"


async def cmd_self(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if _bot_id not in {"bot_1", "bot_3"}:
        await update.message.reply_text("Only bot_1 and bot_3 support /self currently.")
        return

    chat_id = update.effective_chat.id
    state = get_state(chat_id)
    character_prompt = (state.get("character_prompt") or DEFAULT_PERSONA or "").strip()
    await update.message.reply_text("Generating self portrait… 生成中，可继续聊天。")

    async def _do_self_and_send():
        path, err = await asyncio.to_thread(_generate_self_portrait_image, character_prompt)
        if err:
            await send_text_chunked(context.bot, chat_id, err)
            return
        try:
            with open(path, "rb") as f:
                caption = "Self portrait"
                if len(caption) > TELEGRAM_MAX_CAPTION_LENGTH:
                    caption = caption[:TELEGRAM_MAX_CAPTION_LENGTH]
                await asyncio.wait_for(
                    context.bot.send_photo(
                        chat_id=chat_id,
                        photo=f,
                        caption=caption,
                    ),
                    timeout=TELEGRAM_SEND_TIMEOUT_SEC,
                )
        except Exception as e:
            await send_text_chunked(context.bot, chat_id, f"Failed to send self portrait image: {e!s}")

    asyncio.create_task(_do_self_and_send())


async def cmd_now(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if _bot_id not in {"bot_1", "bot_3"}:
        await update.message.reply_text("Only bot_1 and bot_3 support /now currently.")
        return
    chat_id = update.effective_chat.id
    state = get_state(chat_id)
    history = state.get("history") or []
    if len(history) < 2:
        await update.message.reply_text("No conversation yet. Chat at least 2 turns first, then try /now.")
        return

    story_state = _sanitize_story_state(state.get("story_state")) if IS_BOT_STORY_ENABLED else None
    if story_state:
        updated_scene = ""
        if _STORY_LLM_SCENE_RECONCILE:
            updated_scene = _infer_scene_from_history(
                history,
                xai_key=os.environ.get("XAI_API_KEY", ""),
                fallback_scene_id=story_state.get("current_scene") or "",
            )
        if updated_scene:
            story_state["current_scene"] = _normalize_story_scene(updated_scene)
            state["story_state"] = story_state
            _save_states()

    history_snapshot = list(history)
    character_prompt = (state.get("character_prompt") or DEFAULT_PERSONA or "").strip()
    await update.message.reply_text("Generating 2 images from recent conversation… 生成中，可继续聊天。")

    async def _do_now_and_send():
        print(f"[runner] /now requested for chat {chat_id}", flush=True)
        paths, now_visual_fields, err = await asyncio.to_thread(
            _generate_now_image,
            character_prompt,
            history_snapshot,
            state.get("story_state"),
            state.get("last_now_visual_fields"),
        )
        if err:
            await send_text_chunked(context.bot, chat_id, err)
            print(f"[runner] /now failed for chat {chat_id}: {err}", flush=True)
            return
        if isinstance(now_visual_fields, dict):
            state["last_now_visual_fields"] = _normalize_now_visual_fields(now_visual_fields)
            _save_states()
        try:
            caption = "Now"
            if len(caption) > TELEGRAM_MAX_CAPTION_LENGTH:
                caption = caption[:TELEGRAM_MAX_CAPTION_LENGTH]
            send_timeout = max(120.0, TELEGRAM_SEND_TIMEOUT_SEC) * max(1, len(paths))
            sent_count = 0
            for i, image_path in enumerate(paths):
                with open(image_path, "rb") as f:
                    await asyncio.wait_for(
                        context.bot.send_photo(
                            chat_id=chat_id,
                            photo=f,
                            caption=caption if i == 0 else None,
                        ),
                        timeout=send_timeout,
                    )
                sent_count += 1
            print(f"[runner] /now sent images for chat {chat_id}, count={sent_count}", flush=True)
        except Exception as e:
            if "TimeoutError" in str(type(e)) and "Timeout" not in str(e):
                msg = "Failed to send images: timed out."
            else:
                msg = f"Failed to send images: {e!s}"
            await send_text_chunked(context.bot, chat_id, msg)
            print(f"[runner] /now send failed for chat {chat_id}: {e}", flush=True)

    asyncio.create_task(_do_now_and_send())


async def cmd_nsfw_on(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if _bot_id not in {"bot_1", "bot_3"}:
        await update.message.reply_text("NSFW control is only available for bot_1 and bot_3 image generation.")
        return
    level = _set_nsfw_level("nsfw_max")
    await update.message.reply_text(f"NSFW level switched to `{level}` (/nsfw_ON).")


async def cmd_nsfw_off(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if _bot_id not in {"bot_1", "bot_3"}:
        await update.message.reply_text("NSFW control is only available for bot_1 and bot_3 image generation.")
        return
    level = _set_nsfw_level("moderate")
    await update.message.reply_text(f"NSFW level switched to `{level}` (/nsfw_OFF).")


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
    if IS_BOT3:
        character_prompt = (
            character_prompt
            + "\n\n"
            + "【System constraint】本次 /snap 生成的故事正文请用日语（日文）完整撰写，不要使用中文或英文。"
        )
    xai_key = os.environ.get("XAI_API_KEY", "").strip()

    async def _do_snap_and_send():
        try:
            snap_started = time.monotonic()
            gallery_list, story, error_msg, new_snap_count = await asyncio.wait_for(
                asyncio.to_thread(
                    _run_snap_to_completion,
                    entries,
                    character_prompt,
                    xai_key,
                    state.get("last_snap_entry_count"),
                ),
                timeout=SNAP_GENERATION_TIMEOUT_SEC,
            )
            _log(f"/snap generation finished for chat {chat_id} in {time.monotonic() - snap_started:.2f}s.")
            if error_msg:
                await send_text_chunked(bot, chat_id, error_msg)
            else:
                if new_snap_count is not None:
                    state["last_snap_entry_count"] = new_snap_count
                    _save_states()
                photo_count = len(gallery_list)
                for photo_index, (path, caption) in enumerate(gallery_list, start=1):
                    photo_started = time.monotonic()
                    if path and os.path.isfile(path):
                        cap = (caption or "")[:TELEGRAM_MAX_CAPTION_LENGTH]
                        with open(path, "rb") as f:
                            await asyncio.wait_for(
                                bot.send_photo(chat_id, photo=f, caption=cap),
                                timeout=TELEGRAM_SEND_TIMEOUT_SEC * max(1, photo_count),
                            )
                        _log(
                            f"/snap sent image {photo_index}/{photo_count} for chat {chat_id} "
                            f"in {time.monotonic() - photo_started:.2f}s."
                        )
                await send_text_chunked(bot, chat_id, story)
        except asyncio.TimeoutError:
            _log(f"/snap timed out for chat {chat_id}.")
            await send_text_chunked(bot, chat_id, "Snapshot failed: Timed out.")
        except Exception as e:
            await send_text_chunked(bot, chat_id, f"Snapshot failed: {e!s}")

    asyncio.create_task(_do_snap_and_send())


def _clear_global_memory() -> str:
    """Clear long-term memory files and vector index artifacts. Return '' on success, error message on failure."""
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
            for f in sorted(memory_dir.rglob("*"), reverse=True):
                try:
                    if f.is_file() or f.is_symlink():
                        f.unlink()
                    elif f.is_dir():
                        f.rmdir()
                except Exception:
                    pass
        index_path = Path(getattr(_cb, "MEMORY_INDEX_PATH", "") or (workspace_dir / ".memory_index.sqlite"))
        for p in (index_path, Path(str(index_path) + "-wal"), Path(str(index_path) + "-shm")):
            if p.exists():
                p.unlink()
        if hasattr(_cb, "_MEMORY_FLUSH_CURSOR_TURNS"):
            _cb._MEMORY_FLUSH_CURSOR_TURNS = 0
        return ""
    except Exception as e:
        return str(e)


def _clear_current_bot_snap_artifacts() -> str:
    """Clear per-bot /snap artifacts that may carry context across turns."""
    try:
        story_path = CHAT_LOG_DIR / "story.md"
        snap_state_path = CHAT_LOG_DIR / "snap_state.json"
        snap_character_design_path = CHAT_LOG_DIR / "snap_character_design.txt"

        for p in (story_path, snap_state_path, snap_character_design_path):
            if not p:
                continue
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("", encoding="utf-8")
            except Exception:
                pass
        return ""
    except Exception as e:
        return str(e)


def _get_today_bot4_memory_files() -> list[str]:
    workspace = getattr(_cb, "WORKSPACE_DIR", None)
    if not workspace:
        return []
    today = datetime.now().strftime("%Y-%m-%d")
    memory_dir = Path(workspace) / "memory"
    if not memory_dir.is_dir():
        return []
    files = []
    for p in sorted(memory_dir.glob("*.md"), reverse=True):
        if p.is_file() and p.name.startswith(today):
            files.append(str(p))
    return files


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Clear this chat's history and global long-term memory."""
    chat_id = update.effective_chat.id
    _log(f"/clear requested for chat {chat_id}")
    await send_text_chunked(context.bot, chat_id, "正在清空本对话历史与长期记忆，请稍候…")
    state = get_state(chat_id)
    state["history"] = []
    state["character_prompt"] = DEFAULT_PERSONA
    state["last_snap_entry_count"] = None
    if IS_BOT_STORY_ENABLED:
        state["story_state"] = _default_story_state()
    if IS_BOT4:
        state["bot4_mode"] = "idle"
        state["bot4_raw_note"] = ""
        state["bot4_draft_note"] = ""
        state["bot4_note_queue"] = []
    _save_states()

    mem_err = await asyncio.to_thread(_clear_global_memory)
    story_err = await asyncio.to_thread(_clear_current_bot_snap_artifacts)

    if mem_err or story_err:
        problems = "；".join(x for x in (mem_err, story_err) if x)
        await send_text_chunked(context.bot, chat_id, f"对话历史已清空。长期记忆清除时出错：{problems}")
        _log(f"/clear completed with clear failure for chat {chat_id}: {problems}")
    else:
        _log(f"/clear completed for chat {chat_id}")
        await send_text_chunked(context.bot, chat_id, "已清空本对话历史、长期记忆与剧情上下文。")


async def cmd_memory(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not IS_BOT4:
        await update.message.reply_text("This command is only available in thought_keeper_bot.")
        return
    chat_id = update.effective_chat.id
    memory_files = await asyncio.to_thread(_get_today_bot4_memory_files)
    if not memory_files:
        await send_text_chunked(context.bot, chat_id, "今天还没有记录到本地 .md 记要。")
        return

    sent = 0
    for memory_file in memory_files:
        if os.path.isfile(memory_file):
            sent += 1
            await send_report_file(context.bot, chat_id, memory_file, f"bot4 memory: {os.path.basename(memory_file)}")
    if sent == 0:
        await send_text_chunked(context.bot, chat_id, "今天没有可发送的记录文件。")
    else:
        await send_text_chunked(context.bot, chat_id, f"已发送今日记要文件（{sent}）")


async def cmd_confirm(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not IS_BOT4:
        await update.message.reply_text("This command is only available in thought_keeper_bot.")
        return
    chat_id = update.effective_chat.id
    async with _get_bot4_lock(chat_id):
        state = get_state(chat_id)
        queue = _bot4_pending_queue(state)
        if not queue:
            await send_text_chunked(context.bot, chat_id, "当前没有待确认的草稿。请先发 /check。")
            return
        draft = (queue[0].get("draft_note") or "").strip()
        if not draft:
            await send_text_chunked(context.bot, chat_id, "当前待确认草稿为空，已跳过。")
            queue.pop(0)
            state["bot4_note_queue"] = queue
            _sync_bot4_active_note(state)
            _save_states()
            return
        success, detail = await asyncio.to_thread(_persist_note_to_memory, draft)
        if not success:
            await send_text_chunked(context.bot, chat_id, f"保存失败：{detail}")
            return
        queue.pop(0)
        state["bot4_note_queue"] = queue
        _sync_bot4_active_note(state)
        _save_states()
    state["history"] = state.get("history", [])
    _append_conversation_log(state.get("character_prompt", ""), "[save_note]", f"已保存语音草稿：{draft}")
    remaining = len(_bot4_pending_queue(state))
    if remaining:
        await send_text_chunked(
            context.bot,
            chat_id,
            (
                f"已保存到向量数据库：{detail}\n"
                f"还剩 {remaining} 条待确认。\n"
                "输入 /check 继续下一条。"
            ),
        )
    else:
        await send_text_chunked(
            context.bot,
            chat_id,
            "已保存到向量数据库。你可继续发送下一条语音，或直接提问（仅基于已保存笔记回答）。",
        )


async def cmd_check(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not IS_BOT4:
        await update.message.reply_text("This command is only available in thought_keeper_bot.")
        return
    chat_id = update.effective_chat.id
    async with _get_bot4_lock(chat_id):
        state = get_state(chat_id)
        queue = _bot4_pending_queue(state)
        if not queue:
            _sync_bot4_active_note(state)
            _save_states()
            await send_text_chunked(context.bot, chat_id, "当前没有待确认的语音记录。")
            return

        _sync_bot4_active_note(state)
        state["bot4_note_queue"] = queue
        current = queue[0]
        _save_states()
        await send_text_chunked(
            context.bot,
            chat_id,
            (
                "【待确认】第1条（共 {} 条）\n\n".format(len(queue))
                + "原文：\n"
                + (current.get("raw_note") or "")
                + "\n\n改写：\n"
                + (current.get("draft_note") or "")
                + "\n\n如果要修改，直接回复修改要求；满意请回 /r。"
            ),
        )


async def handle_voice_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not IS_BOT4:
        await update.message.reply_text("Voice messages are only enabled for thought_keeper_bot.")
        return
    if not update.message or not update.message.voice:
        return
    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id, "typing")
    tmp_path = None
    try:
        tg_file = await context.bot.get_file(update.message.voice.file_id)
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
            tmp_path = tmp.name
        await tg_file.download_to_drive(custom_path=tmp_path)
        transcript, err = await asyncio.to_thread(_transcribe_voice_to_text, tmp_path)
        if err:
            await send_text_chunked(context.bot, chat_id, err)
            return
        rewritten, rewrite_err = await asyncio.to_thread(_rewrite_note_with_lm, transcript)
        if rewrite_err:
            _log(f"bot4 rewrite warning for chat {chat_id}: {rewrite_err}")
            rewritten = rewritten or transcript
        async with _get_bot4_lock(chat_id):
            state = get_state(chat_id)
            queue = _bot4_pending_queue(state)
            queue.append({"raw_note": transcript, "draft_note": rewritten})
            if len(queue) > 64:
                queue = queue[-64:]
            state["bot4_note_queue"] = queue
            _sync_bot4_active_note(state)
            _save_states()
            queue_len = len(queue)
        if rewrite_err:
            await send_text_chunked(
                context.bot,
                chat_id,
                f"语音已入队（{queue_len} 条），如需查看请发送 /check。",
            )
        else:
            await send_text_chunked(
                context.bot,
                chat_id,
                f"语音已入队（{queue_len} 条），发送 /check 逐条确认。",
            )
    except Exception as e:
        _log(f"handle_voice_message failed: {e!r}")
        await send_text_chunked(context.bot, chat_id, "处理语音消息失败，请稍后再试。")
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


async def _handle_bot4_text_query(update: Update, context: ContextTypes.DEFAULT_TYPE, state: dict, user_msg: str):
    if state.get("bot4_mode") == BOT4_PENDING_MODE:
        chat_id = update.effective_chat.id
        async with _get_bot4_lock(chat_id):
            state = get_state(chat_id)
            queue = _bot4_pending_queue(state)
            if not queue:
                state["bot4_note_queue"] = []
                _sync_bot4_active_note(state)
                _save_states()
                return False
            revised, err = await asyncio.to_thread(_rewrite_note_with_lm, queue[0].get("draft_note", ""), instruction=user_msg)
            if err:
                _log(f"bot4 refine warning for chat {chat_id}: {err}")
            queue[0]["draft_note"] = revised
            state["bot4_note_queue"] = queue
            state["bot4_draft_note"] = revised
            _sync_bot4_active_note(state)
            _save_states()
        await send_text_chunked(
            context.bot,
            chat_id,
            "已按你的要求更新：\n\n"
            f"{revised}\n\n"
            "如果满意请回 /r；如需进一步修改继续发你的要求。",
        )
        return True

    answer, err = await asyncio.to_thread(_answer_from_memory_only, user_msg, xai_key=(os.environ.get("XAI_API_KEY") or "").strip())
    if err:
        _log(f"bot4 memory-only answer warning for chat {update.effective_chat.id}: {err}")
    state["history"] = list(state.get("history", []))
    state["history"].append((user_msg, answer))
    _append_conversation_log(state.get("character_prompt", ""), user_msg, answer)
    _save_states()
    await send_text_chunked(context.bot, update.effective_chat.id, answer)
    return True


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    user_msg = (update.message.text or "").strip()
    if not user_msg:
        return

    state = get_state(chat_id)
    await context.bot.send_chat_action(chat_id, "typing")

    use_vector = os.environ.get("MEMORY_SEARCH_ENABLED", "").strip().lower() in ("1", "true", "yes")
    enable_skill_exec = os.environ.get("SKILL_EXEC_ENABLED", "").strip().lower() in ("1", "true", "yes")

    if IS_BOT4 and await _handle_bot4_text_query(update, context, state, user_msg):
        return

    if enable_skill_exec and await _handle_skill_invocation_message(context.bot, chat_id, state, user_msg):
        _save_states()
        return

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
                    _resolve_skill_output_dir("news_summary"),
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
            output_dir = _resolve_skill_output_dir("public_financial_analysis")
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

    if enable_skill_exec and _is_web_search_intent(user_msg):
        executable = _cb.get_executable_skills()
        if "Web Search" in executable:
            web_output_dir = _resolve_skill_output_dir("web_search")
            query = _extract_web_search_query(user_msg)
            if not query:
                await send_text_chunked(
                    context.bot,
                    chat_id,
                    "I can run this in background. Please share a topic to search, for example: 'web search AI agent investing'.",
                )
                return
            ack = (
                f"Got it. I started a background web search: {query}. "
                "You can keep chatting; I will send the report when it is ready."
            )
            state["history"] = list(state["history"]) + [(user_msg, ack)]
            _append_conversation_log(state["character_prompt"], user_msg, ack)
            _save_states()
            await send_text_chunked(context.bot, chat_id, ack)
            asyncio.create_task(
                _run_web_search_and_send(
                    context.bot,
                    chat_id,
                    state["character_prompt"] or "",
                    query,
                    output_dir=web_output_dir,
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
            output_dir = _resolve_skill_output_dir("company_research")
            asyncio.create_task(
                _run_company_research_and_send(
                    context.bot,
                    chat_id,
                    state["character_prompt"] or "",
                    company,
                    depth,
                    output_dir,
                )
            )
            return

    if _bot_id == "research_bot" and enable_skill_exec and _is_reports_folder_query(user_msg):
        reply, err = await asyncio.to_thread(_answer_from_reports_only, user_msg)
        if err:
            await send_text_chunked(context.bot, chat_id, f"我暂时没法直接读取报告：{err}。")
            return
        if not reply:
            await send_text_chunked(context.bot, chat_id, "当前检索到的报告不足以回答该问题，建议先补跑相关报告。")
            return
        state["history"] = list(state["history"]) + [(user_msg, reply)]
        _append_conversation_log(state["character_prompt"], user_msg, reply)
        _save_states()
        await send_text_chunked(context.bot, chat_id, reply)
        return

    full_reply = ""
    history_for_state = list(state["history"])
    call_character_prompt = state["character_prompt"]
    scene_action_notes: list[str] = []
    scene_progress_text: str | None = None

    if IS_BOT_STORY_ENABLED and _STORY_PROACTIVE_ENABLED:
        story_state = _sanitize_story_state(state.get("story_state"))
        story_state_before = dict(story_state)
        story_state["turn_count"] = int(story_state.get("turn_count", 0)) + 1
        actions = _build_scene_turn_actions(
            story_state=story_state,
            user_text=user_msg,
            scenes=BOT3_SCENES,
            move_keywords=BOT3_MOVE_KEYWORDS,
        )
        scene_action_notes = _scene_execute_actions(story_state, actions)
        scene_progress_text = _scene_progress_header(actions, story_state_before, story_state)
        state["story_state"] = story_state
        call_character_prompt = (state["character_prompt"] or "") + "\n\n" + _scene_runtime_prompt(story_state)

    for h, _m, _s, wav_path in stream_chat(
        call_character_prompt,
        state["history"],
        user_msg,
        enable_tts=False,
        tts_api_key="",
        tts_backend="dashscope",
        chat_backend="grok",
        xai_api_key=os.environ.get("XAI_API_KEY", ""),
        use_memory=True,
        use_vector_search=use_vector,
        enable_skill_exec=False,
    ):
        if h:
            pairs = _history_to_tuples(h)
            if pairs:
                last_user, last_asst = pairs[-1]
                full_reply = last_asst or ""
                history_for_state = [(u, a) for u, a in pairs]

    if scene_action_notes:
        action_prefix = " ".join(scene_action_notes).strip()
        full_reply = (f"{action_prefix}\n\n{full_reply}").strip() if full_reply else action_prefix
        if history_for_state:
            last_user, _last_asst = history_for_state[-1]
            history_for_state[-1] = (last_user, full_reply)

    if scene_progress_text and _STORY_PROGRESS_HEADER_ENABLED:
        if full_reply:
            full_reply = f"{scene_progress_text}\n\n{full_reply}"
        else:
            full_reply = scene_progress_text

    if IS_BOT_STORY_ENABLED:
        story_state = _sanitize_story_state(state.get("story_state"))
        _update_story_scene_from_text(story_state, user_msg, full_reply)
        state["story_state"] = story_state
        full_reply = _remove_scene_track_lines(full_reply)
        full_reply = _append_scene_track_prefix(story_state, full_reply)

    state["history"] = history_for_state
    _append_conversation_log(state["character_prompt"], user_msg, full_reply)
    _save_states()

    await send_text_chunked(context.bot, chat_id, full_reply)


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env")

    _acquire_runner_lock(_bot_id, token)

    t = threading.Thread(target=_run_config_browser, daemon=True)
    t.start()

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    if not IS_BOT4:
        app.add_handler(CommandHandler("snap", cmd_snap))
        if _bot_id in {"bot_1", "bot_3"}:
            app.add_handler(CommandHandler("nsfw_ON", cmd_nsfw_on))
            app.add_handler(CommandHandler("nsfw_OFF", cmd_nsfw_off))
            app.add_handler(CommandHandler("nsfw_on", cmd_nsfw_on))
            app.add_handler(CommandHandler("nsfw_off", cmd_nsfw_off))
            app.add_handler(CommandHandler("self", cmd_self))
            app.add_handler(CommandHandler("now", cmd_now))
    app.add_handler(CommandHandler("clear", cmd_clear))
    if IS_BOT4:
        app.add_handler(CommandHandler("check", cmd_check))
        app.add_handler(CommandHandler("memory", cmd_memory))
        app.add_handler(CommandHandler("r", cmd_confirm))
        app.add_handler(MessageHandler(filters.VOICE, handle_voice_message))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_error_handler(on_error)
    if IS_BOT4:
        _start_bot4_memory_email_scheduler()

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
        except Exception as exc:
            attempts += 1
            if max_retries and attempts >= max_retries:
                print(f"[runner] Exiting after {attempts} Telegram polling failures: {exc}", flush=True)
                raise

            wait_sec = min(max_delay, retry_delay * (2 ** (attempts - 1)))
            print(
                f"[runner] Telegram polling crashed ({type(exc).__name__}: {exc}). "
                f"Retry {attempts}/{max_retries or 'inf'} in {wait_sec}s...",
            )
            time.sleep(wait_sec)
            continue


if __name__ == "__main__":
    main()
