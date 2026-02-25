#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OpenClaw Skill: Web Search
Fact-based web research for technology/product/market/investment topics.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import os
import re
import sys
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus, urlparse
from typing import Any

import requests

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()
    _script_dir = Path(__file__).resolve().parent
    load_dotenv(_script_dir / ".." / ".." / ".env")
    try:
        project_root = _script_dir.parents[3]
        load_dotenv(project_root / ".env")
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
        base_dir = Path(os.path.dirname(os.path.abspath(__file__))).resolve().parents[2]

    reports_root = base_dir / "reports"
    if reports_root.is_dir():
        return os.path.normpath(str(reports_root / feature_dir))
    if reports_root.is_symlink():
        fallback_root = base_dir / "runtime_reports"
        return os.path.normpath(str(fallback_root / feature_dir))

    return os.path.normpath(str(reports_root / feature_dir))


DEFAULT_OUTPUT_DIR = _resolve_default_output_dir("web_search")
XAI_CHAT_URL = "https://api.x.ai/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 12
LLM_TIMEOUT_SECONDS = 120
ITEMS_PER_PROFILE = 6
DEFAULT_MAX_ITEMS = 12

PROFILE_QUERIES = (
    ("Reuters", "site:reuters.com {query}"),
    ("AP", "site:apnews.com {query}"),
    ("Bloomberg", "site:bloomberg.com {query}"),
    ("TechCrunch", "site:techcrunch.com {query}"),
    ("General", "{query}"),
)
QUERY_ALIAS_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("razar", "razer"),
    ("雷蛇", "Razer"),
)
MAX_QUERY_VARIANTS = 5


def _build_query_variants(raw_query: str) -> list[str]:
    q = (raw_query or "").strip().strip("`\"'")
    if not q:
        return []

    def clean(value: str) -> str:
        value = value.replace("/", " ").replace("\\", " ")
        value = " ".join(value.split())
        return re.sub(r"\s+", " ", value).strip()

    def add_variant(value: str, out: list[str], seen: set[str]) -> None:
        variant = clean(value)
        if not variant:
            return
        key = variant.lower()
        if key in seen:
            return
        seen.add(key)
        out.append(variant)

    out: list[str] = []
    seen: set[str] = set()
    add_variant(q, out, seen)

    # Split by slash variants to avoid treating "A/B" as one over-constrained token.
    slash_parts = [p.strip() for p in re.split(r"\s*[\\/]\s*", q) if p.strip()]
    if slash_parts and len(slash_parts) > 1:
        add_variant(" ".join(slash_parts), out, seen)
        for part in slash_parts:
            add_variant(part, out, seen)

    # Also try without slash symbols for search engines that tokenize poorly on '/'
    no_slash_query = re.sub(r"[\\/]+", " ", q)
    add_variant(no_slash_query, out, seen)
    no_punct_query = re.sub(r"[、，,;；]+", " ", q)
    add_variant(no_punct_query, out, seen)

    # Alias corrections for common ambiguous terms.
    for src, dst in QUERY_ALIAS_REPLACEMENTS:
        lowered = q.lower()
        src_lower = src.lower()
        if src_lower in lowered:
            if re.search(r"[\u4e00-\u9fff]", src):
                pattern = re.compile(re.escape(src), flags=re.I)
            else:
                pattern = re.compile(rf"\b{re.escape(src)}\b", flags=re.I)
            add_variant(pattern.sub(dst, q), out, seen)
            add_variant(pattern.sub(dst.upper(), q), out, seen)

    # If a mixed-language query exists, try an English-only fallback.
    if re.search(r"[\u4e00-\u9fff]", q):
        compact_ascii = re.sub(r"[\u4e00-\u9fff]", " ", q)
        compact_ascii = re.sub(r"\s+", " ", compact_ascii).strip()
        add_variant(compact_ascii, out, seen)

    return out[:MAX_QUERY_VARIANTS]


def _safe_filename(value: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", value or "")
    s = s.strip("._")
    return s[:80] or "web_search"


def _strip_html(value: str) -> str:
    if not value:
        return ""
    txt = re.sub(r"<style[^>]*>.*?</style>", "", value, flags=re.S | re.I)
    txt = re.sub(r"<script[^>]*>.*?</script>", "", txt, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _extract_node_text(node: Any, names: list[str]) -> str:
    if node is None:
        return ""
    for name in names:
        for candidate in (name, f"{{*}}{name}"):
            child = node.find(candidate)
            if child is not None and (child.text or "").strip():
                return (child.text or "").strip()
        # Namespace fallback
        for child in list(node):
            if child.tag.split("}")[-1] == name:
                text = (child.text or "").strip()
                if text:
                    return text
    return ""


def _collect_link(node: Any) -> str:
    raw = _extract_node_text(node, ["link"])
    if raw:
        return raw.strip()
    for child in node.findall(".//{*}link"):
        href = (child.attrib or {}).get("href", "").strip()
        if href:
            return href
    return ""


def _parse_published(raw: str) -> tuple[str, float]:
    if not raw:
        return "", 0.0
    try:
        parsed = parsedate_to_datetime(raw)
        if parsed is None:
            raise ValueError("parse failed")
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=None)
        return parsed.isoformat(), parsed.timestamp()
    except Exception:
        return "", 0.0


def _normalize_url(url: str) -> str:
    if not (url or "").strip():
        return ""
    return (url or "").strip().split("?", 1)[0].strip()


def _load_feed(url: str) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; OpenClawWebSearch/1.0; +https://local-bot)"
    }
    resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.text or ""


def _build_rss_url(query: str) -> str:
    return f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"


def _fetch_feed_items(query: str, profile_label: str, max_items: int = ITEMS_PER_PROFILE) -> list[dict[str, str]]:
    search_url = _build_rss_url(query)
    items: list[dict[str, str]] = []
    xml_text = _load_feed(search_url)
    try:
        import xml.etree.ElementTree as ET
    except Exception:
        return items

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return items

    entries = root.findall(".//item")
    if not entries:
        entries = root.findall(".//{*}entry")

    for entry in entries[: max_items * 2]:
        title = _strip_html(_extract_node_text(entry, ["title"]))
        link = _collect_link(entry)
        if not title or not link:
            continue
        raw_summary = _extract_node_text(entry, ["description", "summary", "content", "content:encoded"])
        if not raw_summary:
            raw_summary = _extract_node_text(entry, ["encoded"])
        summary = _strip_html(raw_summary)
        if not summary:
            summary = "Summary not available from feed; verify from original source."
        published_raw = _extract_node_text(entry, ["pubDate", "published", "updated"])
        published_iso, published_ts = _parse_published(published_raw)
        parsed_url = urlparse(link)
        domain = parsed_url.netloc.lower().replace("www.", "")
        items.append(
            {
                "title": title,
                "url": _normalize_url(link),
                "summary": summary,
                "source": domain or profile_label,
                "source_tool": profile_label,
                "published": published_iso,
                "published_ts": str(published_ts),
            }
        )
        if len(items) >= max_items:
            break

    return items


def _dedupe_items(items: list[dict[str, str]]) -> list[dict[str, str]]:
    seen = set()
    out: list[dict[str, str]] = []
    for item in items:
        url = _normalize_url(item.get("url", ""))
        if not url or url in seen:
            continue
        seen.add(url)
        out.append(item)
    return out


def _collect_from_sources(query: str, max_items: int) -> list[dict[str, str]]:
    profiles = list(PROFILE_QUERIES)
    query_variants = _build_query_variants(query)
    if not query_variants:
        query_variants = [query]

    # Use more recall for potentially ambiguous terms.
    max_per_query = max(2, max_items // max(1, len(query_variants)))
    max_per_query = min(4, max_per_query)

    out: list[dict[str, str]] = []
    query_jobs: list[tuple[str, str]] = [
        (source_label, query_tpl.format(query=q))
        for source_label, query_tpl in profiles
        for q in query_variants
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, max(1, len(query_jobs)))) as ex:
        futures = [
            ex.submit(_fetch_feed_items, query_term, source_label, max_per_query)
            for source_label, query_term in query_jobs
        ]
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception:
                continue
            if not result:
                continue
            out.extend(result)

    out = sorted(_dedupe_items(out), key=lambda item: float(item.get("published_ts", 0)), reverse=True)
    return out[:max_items]


def _extract_browse_snippet(url: str) -> str:
    if not url:
        return ""
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; OpenClawWebSearch/1.0; +https://local-bot)"
    }
    resp = requests.get(url, headers=headers, timeout=12)
    if resp.status_code >= 400:
        return ""
    text = resp.text or ""
    if not text:
        return ""
    matchers = [
        r"<meta[^>]+(?:name|property)=[\"'](?:description|og:description)[\"'][^>]+content=[\"']([^\"']+)[\"']",
        r"<meta[^>]+content=[\"']([^\"']+)[\"'][^>]+(?:name|property)=[\"'](?:description|og:description)[\"']",
    ]
    for pattern in matchers:
        m = re.search(pattern, text, flags=re.I | re.S)
        if m:
            v = _strip_html(m.group(1))
            if v:
                return v[:360]
    # Fallback to first paragraph-like chunk.
    body = re.sub(r"<[^>]+>", " ", text)
    body = html.unescape(body)
    body = re.sub(r"\s+", " ", body).strip()
    return body[:360]


def _enrich_with_browse(items: list[dict[str, str]], max_items: int = 4) -> None:
    to_enrich = items[:max_items]
    if not to_enrich:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        future_to_idx = {
            ex.submit(_extract_browse_snippet, item.get("url", "")): i for i, item in enumerate(to_enrich)
        }
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                snippet = future.result()
            except Exception:
                snippet = ""
            if snippet:
                to_enrich[idx]["browse_summary"] = snippet


def _highlight_metrics(text: str) -> str:
    if not text:
        return text
    return re.sub(r"\$?\b\d+(?:\.\d+)?(?:\s*(?:bn|billion|mn|million|k|千|万|亿|％|%|basis points|bps|x))?\b", r"**\g<0>**", text)


def _fallback_report(query: str, items: list[dict[str, str]], query_variants: list[str] | None = None) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    used_variants = query_variants or _build_query_variants(query)
    lines: list[str] = [
        f"# Web Search Research: {query}",
        "",
        f"Generated: {now}",
        "",
        "## Evidence",
    ]
    if not items:
        lines.append("No reliable item was collected for this query. Try refining the topic or removing ambiguous terms.")
        if used_variants:
            lines.append("")
            lines.append("## Query Variants Tried")
            lines.extend([f"- {v}" for v in used_variants])
        lines.append("")
        lines.append("## VC take")
        lines.append("- Unable to build a reliable conclusion from available sources.")
        lines.append("- Need more precise scope for follow-up research.")
        return "\n".join(lines)

    lines.append("")
    for idx, item in enumerate(items, start=1):
        src = item.get("source", "unknown")
        lines.append(f"- [web:{idx}] `{src}` {item.get('title', '')}")
        lines.append(f"  - URL: {item.get('url', '')}")
        lines.append(f"  - Summary: { _highlight_metrics(item.get('summary', '')) }")
        if item.get("browse_summary"):
            lines.append(f"  - Browse: { _highlight_metrics(item['browse_summary']) }")
        lines.append("")

    lines.append("## Comparison Matrix")
    lines.append("| Source | Title | Key Evidence |")
    lines.append("| --- | --- | --- |")
    for idx, item in enumerate(items, start=1):
        title = (item.get("title", "") or "").replace("|", "｜")
        evidence = (item.get("summary", "") or "").replace("|", "｜")
        if item.get("browse_summary"):
            evidence = f"{item['summary']} {item['browse_summary']}"
        evidence = _highlight_metrics(_strip_html(evidence))
        lines.append(f"| [web:{idx}] | {title} | {evidence[:300]} |")
    lines.append("")

    lines.append("## VC View")
    lines.append("- **Bull case:** The topic currently has data points suggesting early traction and increased market attention.")
    lines.append("- **Base case:** Growth quality is acceptable, but source quality and recency vary across providers.")
    lines.append("- **Bear case:** Some signals may be headline-driven; execution and monetization risk remain unresolved.")
    lines.append("- **Contrarian angle:** If narrative sentiment remains strong while usage depth stays weak, multiple competitors may be over-discounting long-cycle adoption risk.")

    return "\n".join(lines)


def _extract_llm_text(payload: dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            content = (first.get("message") or {}).get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    if isinstance(payload.get("output"), str):
        return (payload.get("output") or "").strip()
    if isinstance(payload.get("output"), dict):
        text = payload["output"].get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    return ""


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


def _coerce_llm_items(payload: dict) -> list[dict[str, str]]:
    raw_items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list):
        return []

    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in raw_items:
        if not isinstance(row, dict):
            continue
        title = (row.get("title") or "").strip()
        url = (row.get("url") or "").strip()
        summary = (row.get("summary") or "").strip()
        source = (row.get("source") or "web").strip()
        if not title or not url or not summary:
            continue
        if not (url.startswith("http://") or url.startswith("https://")):
            continue
        if url in seen:
            continue
        seen.add(url)
        out.append(
            {
                "title": title,
                "url": _normalize_url(url),
                "summary": summary,
                "source": source or "web",
                "source_tool": source or "web",
                "published": "",
                "published_ts": "0",
            }
        )
    return out


def _fetch_items_via_llm(query: str, min_items: int = 4) -> list[dict[str, str]]:
    api_key = (os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY") or "").strip()
    if not api_key:
        return []
    model = (os.getenv("GROK_CHAT_MODEL") or "grok-4-fast-reasoning").strip()

    user_prompt = (
        "Use live web search and return JSON only.\n"
        f'Task: gather fresh, verify-able public items for topic: "{query}".\n'
        f"Need at least {min_items} items if available.\n"
        "Each item must include title, url, summary, source. "
        'Return exactly format: {"report": "web", "items": [{"title":"...","url":"https://...","summary":"2-3 sentences","source":"Reuters"}]}.\n'
        "If a source cannot be verified with a URL, do not include it.\n"
        "Output only strict JSON, no commentary."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a strict research assistant. Only provide verified public-source items."},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 2200,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        response = requests.post(XAI_CHAT_URL, headers=headers, json=payload, timeout=LLM_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        parsed = _extract_json_object(text)
        return _coerce_llm_items(parsed)
    except Exception:
        return []


def _build_llm_prompt(query: str, items: list[dict[str, str]]) -> str:
    payload = []
    for idx, item in enumerate(items, start=1):
        payload.append(
            {
                "id": f"web:{idx}",
                "source": item.get("source", "unknown"),
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "summary": _strip_html(item.get("summary", "")),
            }
        )
    payload_text = json.dumps(payload, ensure_ascii=False, indent=2)
    return (
        "You are a venture analyst working from web evidence only.\n"
        "Produce a concise, factual Markdown research note for the user query.\n\n"
        f'Query: "{query}"\n\n'
        "Requirements:\n"
        "- Use only the evidence provided below.\n"
        "- Keep claims explicit and data-forward.\n"
        "- Include at least one table for comparison.\n"
        "- Bold key numeric metrics.\n"
        '- Cite each claim with inline source tags like [web:1], [web:2].\n'
        "- Include a one-paragraph Bull/Base/Bear framing and one contrarian angle.\n"
        "- If evidence is weak, state what is missing.\n\n"
        "Evidence payload (do not invent extra URLs):\n"
        f"{payload_text}\n"
        "Return Markdown only."
    )


def _llm_report(query: str, items: list[dict[str, str]]) -> str:
    api_key = (os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY") or "").strip()
    if not api_key:
        return ""
    model = (os.getenv("GROK_CHAT_MODEL") or "grok-4-fast-reasoning").strip()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a disciplined VC research analyst."},
            {"role": "user", "content": _build_llm_prompt(query, items)},
        ],
        "temperature": 0.2,
        "max_tokens": 3000,
        "stream": False,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    try:
        resp = requests.post(XAI_CHAT_URL, headers=headers, json=payload, timeout=LLM_TIMEOUT_SECONDS)
        if resp.status_code >= 400:
            return ""
        data = resp.json()
        return _extract_llm_text(data)
    except Exception:
        return ""


def _write_report(query: str, report: str, output_dir: str | None = None) -> str:
    out_dir = os.path.normpath(output_dir or DEFAULT_OUTPUT_DIR)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    filename = f"web_search_{_safe_filename(query)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    return path


def generate_report(query: str, max_items: int = DEFAULT_MAX_ITEMS, output_dir: str | None = None) -> tuple[str, str]:
    query = (query or "").strip()
    if not query:
        raise ValueError("Query is required")

    max_items = max(6, max_items)
    query_variants = _build_query_variants(query)
    collected = _collect_from_sources(query, max_items)
    if len(collected) < max(4, max_items // 2):
        llm_seeded = _fetch_items_via_llm(query, min_items=max(4, max_items // 2))
        if llm_seeded:
            existing_urls = {item.get("url") for item in collected}
            for item in llm_seeded:
                if item.get("url") in existing_urls:
                    continue
                collected.append(item)
                existing_urls.add(item.get("url"))
    collected = sorted(_dedupe_items(collected), key=lambda item: float(item.get("published_ts", 0)), reverse=True)

    _enrich_with_browse(collected, max_items=4)

    report = ""
    llm_text = _llm_report(query, collected) if collected else ""
    if llm_text:
        report = llm_text
    else:
        report = _fallback_report(query, collected, query_variants=query_variants)

    if not report:
        raise RuntimeError("Unable to build web search report.")

    saved_path = _write_report(query, report, output_dir=output_dir)
    return report, saved_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Web Search Skill")
    parser.add_argument("query", nargs="+", help="Research topic to search on the web")
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for markdown reports",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=DEFAULT_MAX_ITEMS,
        help="Maximum number of sources to collect",
    )

    args = parser.parse_args()
    query = " ".join(args.query).strip()
    try:
        report, path = generate_report(query, max_items=max(6, args.max_items), output_dir=args.output)
        print(f"[web_search] Saved to: {path}")
        print("\n[web_search] REPORT_BEGIN\n")
        print(report)
        print("\n[web_search] REPORT_END")
        return 0
    except Exception as e:
        print(f"[web_search] generation failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
