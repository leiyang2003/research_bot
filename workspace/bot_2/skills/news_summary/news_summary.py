#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OpenClaw Skill: News Summary
Collect and summarize target-date news from web sources, then save a markdown report.
"""

import argparse
import html
import json
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone as _tz
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Dict, Iterable, List
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import xml.etree.ElementTree as ET

import requests


try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()
    _script_dir = Path(__file__).resolve().parent
    # Try bot-local and project-level env files used by this Telegram setup.
    load_dotenv(_script_dir / ".." / ".." / ".env")
    try:
        _project_root = _script_dir.parents[3]
        _bot_name = _script_dir.parents[1].name
        load_dotenv(_project_root / ".env")
        load_dotenv(_project_root / f".env.{_bot_name}")
    except Exception:
        pass


def _resolve_default_output_dir(feature_dir: str) -> str:
    explicit_root = (os.environ.get("REPORTS_ROOT") or "").strip()
    if explicit_root:
        return os.path.normpath(os.path.join(os.path.expanduser(explicit_root), feature_dir))

    workspace = (os.environ.get("CHATBOT_WORKSPACE") or "").strip()
    if workspace:
        base_dir = Path(workspace)
    else:
        base_dir = _script_dir.parents[2]

    reports_root = base_dir / "reports"
    if reports_root.is_dir():
        return os.path.normpath(str(reports_root / feature_dir))
    if reports_root.is_symlink():
        fallback_root = base_dir / "runtime_reports"
        return os.path.normpath(str(fallback_root / feature_dir))

    return os.path.normpath(str(reports_root / feature_dir))

DEFAULT_OUTPUT_DIR = _resolve_default_output_dir("news_summary")
DEFAULT_TIMEZONE = "Asia/Shanghai"

MIN_ITEMS_PER_CATEGORY = 2
MIN_TOTAL_ITEMS = 8
MAX_ITEMS_PER_CATEGORY = 4
REQUEST_TIMEOUT_SECONDS = 20
LLM_FALLBACK_TIMEOUT_SECONDS = 90
XAI_CHAT_URL = "https://api.x.ai/v1/chat/completions"

TIMEZONE_ALIASES = {
    "beijing": "Asia/Shanghai",
    "北京时间": "Asia/Shanghai",
    "东京": "Asia/Tokyo",
    "日本时间": "Asia/Tokyo",
    "东京时间": "Asia/Tokyo",
    "纽约": "America/New_York",
    "纽约时间": "America/New_York",
    "utc+8": "UTC+8",
    "utc+9": "UTC+9",
    "utc": "UTC",
    "gmt+8": "UTC+8",
    "gmt+9": "UTC+9",
    "gmt": "UTC",
}

CATEGORIES = ("Finance", "AI", "US-China Relations", "Japan Politics")

TOPIC_ALIASES: Dict[str, str] = {
    "finance": "Finance",
    "financial": "Finance",
    "bank": "Finance",
    "banking": "Finance",
    "market": "Finance",
    "markets": "Finance",
    "securities": "Finance",
    "insurance": "Finance",
    "earnings": "Finance",
    "merger": "Finance",
    "acquisition": "Finance",
    "金融": "Finance",
    "银行": "Finance",
    "证券": "Finance",
    "保险": "Finance",
    "财报": "Finance",
    "ai": "AI",
    "a.i.": "AI",
    "artificial intelligence": "AI",
    "machine learning": "AI",
    "llm": "AI",
    "人工智能": "AI",
    "大语言模型": "AI",
    "机器学习": "AI",
    "us-china relations": "US-China Relations",
    "us-china": "US-China Relations",
    "u.s.-china": "US-China Relations",
    "u.s. china": "US-China Relations",
    "china us": "US-China Relations",
    "china-u.s.": "US-China Relations",
    "trade war": "US-China Relations",
    "tariff": "US-China Relations",
    "中美": "US-China Relations",
    "中美关系": "US-China Relations",
    "中美贸易": "US-China Relations",
    "japan politics": "Japan Politics",
    "japanese politics": "Japan Politics",
    "japan election": "Japan Politics",
    "japan cabinet": "Japan Politics",
    "日本政治": "Japan Politics",
    "日本": "Japan Politics",
    "内阁": "Japan Politics",
    "选举": "Japan Politics",
}

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Finance": [
        "finance", "financial", "market", "markets", "bank", "banking", "stock", "bond", "ipo",
        "earnings", "merger", "acquisition", "regulation", "securities", "insurance", "interest rate",
    ],
    "AI": [
        "ai", "artificial intelligence", "machine learning", "llm", "model", "openai", "anthropic",
        "deepmind", "nvidia", "chatbot", "agentic", "generative",
    ],
    "US-China Relations": [
        "u.s.", "us", "united states", "china", "beijing", "washington", "trade war", "tariff",
        "diplomacy", "bilateral", "semiconductor", "export controls",
    ],
    "Japan Politics": [
        "japan", "japanese", "tokyo", "diet", "ldp", "cabinet", "election", "prime minister",
        "foreign policy", "coalition",
    ],
}

SEARCH_QUERIES: Dict[str, List[str]] = {
    "Finance": [
        "site:reuters.com finance markets banking earnings regulation",
        "site:apnews.com finance markets banking securities insurance",
        "site:bloomberg.com finance markets earnings mergers",
        "site:wsj.com finance markets earnings",
    ],
    "AI": [
        "site:reuters.com artificial intelligence machine learning llm regulation",
        "site:apnews.com artificial intelligence generative ai",
        "site:bloomberg.com ai model regulation",
        "site:techcrunch.com ai",
    ],
    "US-China Relations": [
        "site:reuters.com U.S. China trade diplomacy technology competition",
        "site:apnews.com U.S. China diplomacy trade",
        "site:bloomberg.com U.S. China policy",
    ],
    "Japan Politics": [
        "site:reuters.com Japan politics cabinet election policy",
        "site:apnews.com Japan politics election cabinet",
        "site:nikkei.com Japan politics",
    ],
}

CATEGORY_QUERIES_FALLBACK: Dict[str, List[str]] = {
    "Finance": [
        "site:reuters.com finance markets",
        "site:bloomberg.com finance",
        "site:apnews.com business markets",
    ],
    "AI": [
        "site:reuters.com AI",
        "site:apnews.com artificial intelligence",
        "site:techcrunch.com AI",
    ],
    "US-China Relations": [
        "site:reuters.com U.S. China trade diplomacy",
        "site:apnews.com U.S. China",
        "site:bloomberg.com China U.S.",
    ],
    "Japan Politics": [
        "site:reuters.com Japan politics",
        "site:apnews.com Japan election",
        "site:nikkei.com Japan politics",
    ],
}


def _load_news_feed(url: str) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; NewsSummaryBot/1.0; +https://local-bot)"
    }
    resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.text or ""


def _safe_filename(value: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", value or "")
    s = s.strip("._")
    return s[:80] or "timezone"

def _strip_html(value: str) -> str:
    if not value:
        return ""
    txt = re.sub(r"<[^>]+>", "", html.unescape(value))
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _collect_node_text(node: ET.Element, names: Iterable[str]) -> str:
    if node is None:
        return ""
    for name in names:
        for candidate in (name, f"{{*}}{name}"):
            try:
                child = node.find(candidate)
            except SyntaxError:
                child = None
            if child is not None and (child.text or "").strip():
                return (child.text or "").strip()
    # Namespace-agnostic fallback
    for child in list(node):
        tag = child.tag.split("}")[-1]
        if tag in set(names):
            text = (child.text or "").strip()
            if text:
                return text
    return ""


def _collect_link_text(node: ET.Element) -> str:
    raw = _collect_node_text(node, ["link"])
    if raw:
        return raw
    # Atom style
    for child in node.findall(".//{*}link"):
        href = (child.attrib or {}).get("href", "").strip()
        if href:
            return href
    return ""


def _resolve_topic_categories(topics_input: str = "", request_text: str = "") -> List[str]:
    ordered: List[str] = []

    def _add(cat: str) -> None:
        if cat in CATEGORIES and cat not in ordered:
            ordered.append(cat)

    # Explicit topics from CLI arguments take priority.
    raw_topics = (topics_input or "").strip()
    if raw_topics and "{" not in raw_topics and "}" not in raw_topics:
        for part in re.split(r"[,\|;/，、]+", raw_topics):
            token = part.strip().lower()
            if not token:
                continue
            mapped = TOPIC_ALIASES.get(token)
            if mapped:
                _add(mapped)
            elif part.strip() in CATEGORIES:
                _add(part.strip())

    # Infer from the user request text if no explicit topics were passed.
    if not ordered:
        text = (request_text or "").lower()
        for key, mapped in TOPIC_ALIASES.items():
            if key and key in text:
                _add(mapped)

    return ordered if ordered else list(CATEGORIES)


def _is_item_relevant(category: str, title: str, summary: str) -> bool:
    kws = CATEGORY_KEYWORDS.get(category) or []
    if not kws:
        return True
    blob = f"{title} {_strip_html(summary)}".lower()
    return any(k.lower() in blob for k in kws)


def _normalize_category(value: str) -> str:
    raw = (value or "").strip()
    if raw in CATEGORIES:
        return raw
    lowered = raw.lower()
    return TOPIC_ALIASES.get(lowered, "")


def _extract_json_object(text: str) -> dict:
    s = (text or "").strip()
    if not s:
        return {}
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    candidate = s[start : end + 1]
    try:
        obj = json.loads(candidate)
    except Exception:
        return {}
    return obj if isinstance(obj, dict) else {}


def _coerce_llm_items(payload: dict, active_categories: List[str]) -> list[dict]:
    items = payload.get("items")
    if not isinstance(items, list):
        return []
    allow = set(active_categories or CATEGORIES)
    out = []
    seen_urls = set()
    for row in items:
        if not isinstance(row, dict):
            continue
        title = (row.get("title") or "").strip()
        url = (row.get("url") or "").strip()
        summary = (row.get("summary") or "").strip()
        category = _normalize_category(row.get("category") or "")
        if not title or not url or not summary:
            continue
        if not (url.startswith("http://") or url.startswith("https://")):
            continue
        if not category or category not in allow:
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        out.append(
            {
                "title": title,
                "url": url,
                "summary": _pad_summary_words(summary, min_words=50, max_words=100),
                "category": category,
                "source": "Grok",
                "summary_source": "model",
            }
        )
    return out


def _fetch_news_via_xai(
    report_date: str,
    timezone_label: str,
    active_categories: List[str],
    min_total: int,
    request_text: str = "",
) -> list[dict]:
    api_key = (os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY") or "").strip()
    if not api_key:
        return []

    model = (os.getenv("GROK_CHAT_MODEL") or "grok-4-fast-reasoning").strip()
    categories_text = ", ".join(active_categories)
    target_count = max(2, min_total)

    system_prompt = (
        "You are a professional news editor. Use live web search and return JSON only."
    )
    user_prompt = (
        f"Task: collect news for {timezone_label} on {report_date} (00:00-24:00 in that timezone).\n"
        f"Topics: {categories_text}\n"
        f"Minimum item count: {target_count}.\n"
        "Each item must include title, url, summary, category. Summary must be 50-100 English words, factual, and concise.\n"
        "Allowed categories only: Finance, AI, US-China Relations, Japan Politics.\n"
        "Preferred sources: Reuters, AP, Bloomberg, NYT, WSJ, CNN, NHK, Nikkei, Asahi, Yomiuri, Kyodo.\n"
        "Do not invent facts or URLs. If a link cannot be verified, do not include that item.\n"
        "If the user explicitly asked for specific topics, do not include other topics.\n"
        f"User request: {request_text or '(none)'}\n\n"
        "Return plain JSON only (no Markdown, no commentary). Format:\n"
        "{\"report_date\":\"YYYY-MM-DD\",\"items\":[{\"title\":\"...\",\"url\":\"https://...\",\"summary\":\"...\",\"category\":\"AI\"}]}"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 2400,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(
            XAI_CHAT_URL,
            headers=headers,
            json=payload,
            timeout=LLM_FALLBACK_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        data = resp.json()
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        obj = _extract_json_object(content)
        if not obj:
            return []
        return _coerce_llm_items(obj, active_categories)
    except Exception:
        return []


def _parse_pub_datetime(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
        if dt is None:
            raise ValueError("parse failed")
        if dt.tzinfo is None:
            return dt.replace(tzinfo=_tz.utc)
        return dt
    except Exception:
        for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
            try:
                dt = datetime.strptime(raw, fmt)
                return dt.replace(tzinfo=_tz.utc)
            except Exception:
                pass
        return None


def _pad_summary_words(text: str, min_words: int = 50, max_words: int = 100) -> str:
    normalized = _strip_html(text or "").strip()
    if not normalized:
        normalized = "This news item has limited source text available; please open the original link for full context."

    body = re.sub(r"\s+", " ", normalized).strip()
    if not body.endswith((".", "!", "?")):
        body = f"{body}."

    filler = (
        " The item includes relevant market signals, policy context, and operational implications. "
        "Readers should consult the linked source for primary figures, exact wording, and any legal details."
    )

    while len(body.split()) < min_words:
        body = (body + filler).strip()

    words = body.split()
    if len(words) > max_words:
        words = words[:max_words]
    summary = " ".join(words)
    if summary and summary[-1] not in ".!?;":
        summary += "."
    return summary


def _summary_from_snippet(title: str, snippet: str) -> str:
    body = _strip_html(snippet or "").strip()
    if not body:
        return _pad_summary_words(f'The article "{title}" has limited source text available. Please verify details from the original link.')

    body = re.sub(r"\s+", " ", body)
    pieces = [s.strip() for s in re.split(r"[.!?;]\s*", body) if s.strip()]
    if not pieces:
        pieces = [body]
    pieces = pieces[:4]
    while len(pieces) < 2:
        pieces.append("Please refer to the original URL for additional details.")
    summary = ". ".join(pieces[:4]).strip()
    if summary and summary[-1] not in ".!?;":
        summary += "."
    return _pad_summary_words(summary)


def _resolve_timezone(raw_tz: str) -> tuple[str, ZoneInfo]:
    label = (raw_tz or "").strip()
    lower = label.lower()
    resolved = TIMEZONE_ALIASES.get(lower, label) if label else DEFAULT_TIMEZONE

    m = re.match(r"(?i)^(utc|gmt)\s*([+-]\d{1,2})(?::?(\d{2}))?$", lower)
    if m:
        sign = 1
        hours = int(m.group(2))
        if hours < 0:
            sign = -1
            hours = abs(hours)
        minutes = int(m.group(3) or 0)
        return resolved, _tz(seconds=(sign * (hours * 3600 + minutes * 60)))

    try:
        tz = ZoneInfo(resolved)
    except (ZoneInfoNotFoundError, ValueError):
        tz = ZoneInfo(DEFAULT_TIMEZONE)
        resolved = DEFAULT_TIMEZONE
    return resolved, tz


def _resolve_report_date(raw_date: str, tz) -> tuple[str, date]:
    today = datetime.now(tz).date()
    token = (raw_date or "").strip()
    if not token:
        token = "yesterday"
    lower = token.lower()

    if lower in {"today", "today's", "今日", "今天"}:
        target = today
    elif lower in {"yesterday", "昨日", "昨天", "昨日的", "昨天的"}:
        target = today - timedelta(days=1)
    else:
        m = re.match(r"^\s*(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})\s*日?\s*$", token)
        if m:
            y, mth, d = m.groups()
            target = date(int(y), int(mth), int(d))
        else:
            m = re.match(r"^\s*(\d{1,2})[-/月](\d{1,2})日?\s*[,，\\s]*?(?:(\d{2,4})\s*)?\s*$", token)
            if m:
                mth, d, y = m.groups()
                year = int(y) if y else today.year
                if year < 100:
                    year += 2000
                target = date(year, int(mth), int(d))
            else:
                target = today - timedelta(days=1)

    return target.isoformat(), target


def _build_rss_url(query: str) -> str:
    return f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"


def _fetch_category_items(
    category: str,
    query: str,
    target_date: date,
    tz,
    source_name: str,
) -> list[dict]:
    url = _build_rss_url(query)
    try:
        xml_text = _load_news_feed(url)
    except Exception as e:
        return []

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    found = []
    entries = root.findall(".//item")
    if not entries:
        entries = root.findall(".//{*}entry")
    if not entries:
        return []

    for entry in entries:
        title = _collect_node_text(entry, ["title"]) or "(no title)"
        link = _collect_link_text(entry)
        if not link:
            continue

        summary = (
            _collect_node_text(entry, ["description", "summary", "content", "content:encoded"])
            or _collect_node_text(entry, ["encoded"])
        )
        if not _is_item_relevant(category, title, summary):
            continue
        pub_raw = _collect_node_text(entry, ["pubDate", "published", "updated"])
        if not pub_raw:
            continue
        pub_dt = _parse_pub_datetime(pub_raw)
        if pub_dt is None:
            continue
        if pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=_tz.utc)
        if pub_dt.astimezone(tz).date() != target_date:
            continue

        found.append({
            "title": title,
            "url": link,
            "summary": summary,
            "category": category,
            "source": source_name,
            "published": pub_dt.astimezone(tz).isoformat(),
            "published_ts": pub_dt.timestamp(),
        })

    return found


def _dedupe_items(items: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for item in items:
        key = item.get("url") or item.get("title")
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def collect_news(
    target_date: date,
    tz,
    category_queries: Dict[str, List[str]],
    categories: List[str] | None = None,
    min_per_category: int = MIN_ITEMS_PER_CATEGORY,
    min_total: int = MIN_TOTAL_ITEMS,
) -> list[dict]:
    active_categories = [c for c in (categories or list(CATEGORIES)) if c in CATEGORIES]
    if not active_categories:
        active_categories = list(CATEGORIES)

    all_items: list[dict] = []
    by_category: dict[str, list[dict]] = {cat: [] for cat in active_categories}

    # 1) Collect by category queries.
    for category in active_categories:
        category_queries_list = category_queries.get(category, [])
        for query in category_queries_list:
            items = _fetch_category_items(category, query, target_date, tz, source_name=category)
            by_category[category].extend(items)
            by_category[category] = _dedupe_items(by_category[category])
            if len(by_category[category]) >= MAX_ITEMS_PER_CATEGORY:
                break
        by_category[category].sort(key=lambda x: x.get("published_ts", 0), reverse=True)
        if len(by_category[category]) < min_per_category:
            # Try broader fallback query for this category.
            for query in CATEGORY_QUERIES_FALLBACK.get(category, []):
                if len(by_category[category]) >= MAX_ITEMS_PER_CATEGORY:
                    break
                items = _fetch_category_items(
                    category,
                    query,
                    target_date,
                    tz,
                    source_name="FallbackSearch",
                )
                by_category[category].extend(items)
                by_category[category] = _dedupe_items(by_category[category])

        by_category[category] = by_category[category][:MAX_ITEMS_PER_CATEGORY]

    for _, items in by_category.items():
        all_items.extend(items)

    # 2) Global fill to reach total quota.
    all_items = _dedupe_items(all_items)
    if len(all_items) < min_total:
        need = min_total - len(all_items)
        seen_urls = {i.get("url") for i in all_items}
        for category in active_categories:
            if need <= 0:
                break
            for query in CATEGORY_QUERIES_FALLBACK.get(category, []):
                if need <= 0:
                    break
                extra = _fetch_category_items(category, query, target_date, tz, source_name="FallbackSearch")
                for item in extra:
                    if len(all_items) >= min_total:
                        break
                    url = item.get("url")
                    if not url or url in seen_urls:
                        continue
                    all_items.append(item)
                    seen_urls.add(url)
                need = min_total - len(all_items)

    all_items = sorted(_dedupe_items(all_items), key=lambda x: x.get("published_ts", 0), reverse=True)
    return all_items


def _build_report_content(
    report_date: str,
    timezone_label: str,
    target_items: list[dict],
    categories: List[str] | None = None,
) -> tuple[str, dict]:
    active_categories = [c for c in (categories or list(CATEGORIES)) if c in CATEGORIES]
    if not active_categories:
        active_categories = list(CATEGORIES)

    report_items = []
    for item in target_items:
        title = item.get("title", "")
        url = item.get("url", "")
        raw_summary = (item.get("summary") or "").strip()
        if item.get("summary_source") == "model" and raw_summary:
            summary = raw_summary
        else:
            summary = _summary_from_snippet(title, raw_summary)
        category = item.get("category", "Finance")
        report_items.append({
            "title": title,
            "url": url,
            "summary": _pad_summary_words(summary, min_words=50, max_words=100) if summary else summary,
            "category": category,
            "published": item.get("published", ""),
            "source": item.get("source", ""),
        })

    by_category = {cat: [] for cat in active_categories}
    for item in report_items:
        category = item.get("category", "Finance")
        if category in by_category:
            by_category[category].append(item)

    lines = [
        f"# News Summary ({report_date})",
        "",
        f"**Timezone**: {timezone_label}",
        f"**Report Date (timezone-normalized)**: {report_date}",
        "",
    ]

    links: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    for category in active_categories:
        lines.append(f"## {category}")
        lines.append("")
        items = by_category.get(category, [])
        if not items:
            lines.append("(No matching items found for this category.)")
            lines.append("")
            continue
        for idx, item in enumerate(items, 1):
            lines.append(f"{idx}. **{item['title']}**")
            lines.append(f"   - Summary: {item['summary']}")
            lines.append("")
            url = (item.get("url") or "").strip()
            title = (item.get("title") or "").strip() or f"Item {idx}"
            if url and url not in seen_urls:
                seen_urls.add(url)
                links.append((title, url))

    if links:
        lines.append("## Reference Links")
        lines.append("")
        for idx, (link_title, link_url) in enumerate(links, 1):
            lines.append(f"{idx}. [{link_title}]({link_url})")
        lines.append("")

    payload = {
        "report_date": report_date,
        "items": [
            {
                "title": item["title"],
                "url": item["url"],
                "summary": item["summary"],
                "category": item["category"],
            }
            for item in report_items
        ],
    }

    lines.append(json.dumps(payload, ensure_ascii=False, indent=2))
    return "\n".join(lines), payload


def _ensure_output_dir(output_dir: str) -> str:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return str(path.resolve())


def _sanitize_output_path(date_str: str, timezone_label: str, output_dir: str) -> Path:
    safe_tz = _safe_filename(timezone_label.replace("/", "_").lower())
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"news_summary_{date_str}_{safe_tz}_{now_str}.md"
    return Path(output_dir) / filename


def build_and_save_report(
    timezone_input: str = DEFAULT_TIMEZONE,
    date_input: str = "yesterday",
    output_dir: str = DEFAULT_OUTPUT_DIR,
    min_total: int = MIN_TOTAL_ITEMS,
    topics_input: str = "",
    request_text: str = "",
) -> tuple[str, dict]:
    timezone_label, tz = _resolve_timezone(timezone_input)
    report_date, target_date = _resolve_report_date(date_input, tz)
    output_dir = _ensure_output_dir(output_dir)
    active_categories = _resolve_topic_categories(topics_input, request_text)
    per_topic_floor = max(2, int(min_total / max(1, len(CATEGORIES))))
    effective_min_total = max(2, min_total) if len(active_categories) > 1 else per_topic_floor
    warning_message = ""

    items = collect_news(
        target_date,
        tz,
        SEARCH_QUERIES,
        categories=active_categories,
        min_total=effective_min_total,
    )
    # Ensure each category has at least minimum items if available.
    final_items = []
    for category in active_categories:
        selected = [i for i in items if i.get("category") == category][:MAX_ITEMS_PER_CATEGORY]
        final_items.extend(selected)

    # If RSS path is empty or too sparse, fallback to Grok web search output.
    if len(final_items) < max(1, effective_min_total // 2):
        llm_items = _fetch_news_via_xai(
            report_date=report_date,
            timezone_label=timezone_label,
            active_categories=active_categories,
            min_total=effective_min_total,
            request_text=request_text,
        )
        if llm_items:
            final_items = llm_items
            warning_message = "RSS results were insufficient; supplemented with Grok live web search."

    if len(final_items) < effective_min_total:
        existing_urls = {i.get("url") for i in final_items}
        for item in items:
            if item.get("url") in existing_urls:
                continue
            final_items.append(item)
            existing_urls.add(item.get("url"))
            if len(final_items) >= effective_min_total:
                break

    if not final_items:
        warning_message = warning_message or "No items matched the requested date (network access or source availability may be limited)."
    else:
        if not warning_message and len(final_items) < effective_min_total:
            warning_message = "Returned fewer items than requested; output includes all available matches."

    report_text, payload = _build_report_content(
        report_date,
        timezone_label,
        final_items,
        categories=active_categories,
    )
    if warning_message:
        report_text = f"⚠️ {warning_message}\n\n" + report_text

    path = _sanitize_output_path(report_date, timezone_label, output_dir)
    path.write_text(report_text, encoding="utf-8")
    return report_text, {"path": str(path), "payload": payload}


def main() -> int:
    parser = argparse.ArgumentParser(description="News Summary Skill")
    parser.add_argument(
        "--timezone",
        type=str,
        default=DEFAULT_TIMEZONE,
        help="Timezone label (e.g., Asia/Shanghai, America/New_York, UTC+8)",
    )
    parser.add_argument(
        "--date",
        type=str,
        default="yesterday",
        help="Target date (YYYY-MM-DD / yesterday / today)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (default: workspace/reports/news_summary)",
    )
    parser.add_argument(
        "--min-total",
        type=int,
        default=MIN_TOTAL_ITEMS,
        help="Minimum total number of items to target",
    )
    parser.add_argument(
        "--topics",
        type=str,
        default="",
        help="Comma-separated topics, e.g. AI or Finance,AI",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Original user request text (for topic inference)",
    )
    args = parser.parse_args()

    try:
        output_dir = args.output or DEFAULT_OUTPUT_DIR
        report_text, result = build_and_save_report(
            args.timezone,
            args.date,
            output_dir,
            min_total=max(MIN_TOTAL_ITEMS, args.min_total),
            topics_input=args.topics,
            request_text=args.query,
        )
    except Exception as e:
        print(f"[news_summary] generation failed: {e}", file=sys.stderr)
        return 1

    print(f"[news_summary] Saved to: {result['path']}")
    print("\n[news_summary] REPORT_BEGIN\n")
    print(report_text)
    print("\n[news_summary] REPORT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
