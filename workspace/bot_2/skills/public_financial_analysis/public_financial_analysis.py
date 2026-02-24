#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""OpenClaw Skill: Public Financial Analysis
Generate a VC-oriented public-company financial analysis using one detailed LLM prompt.
"""

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # pragma: no cover - optional dependency


if load_dotenv is not None:
    load_dotenv()
    _script_dir = Path(__file__).resolve().parent
    _bot_name = _script_dir.parent.name
    load_dotenv(_script_dir / ".." / ".." / ".env")
    load_dotenv(_script_dir / ".." / ".." / ".." / ".env")
    load_dotenv(_script_dir / ".." / ".." / ".." / f".env.{_bot_name}")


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


DEFAULT_OUTPUT_DIR = _resolve_default_output_dir("Financail_analysis")
XAI_CHAT_URL = "https://api.x.ai/v1/chat/completions"
DEFAULT_DEPTH = "standard"


def _llm_api_key() -> str:
    return (os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY") or "").strip()


def _llm_model() -> str:
    return (os.getenv("GROK_CHAT_MODEL") or "grok-4-fast-reasoning").strip()


def _safe_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value or "")
    safe = safe.strip("._")
    return safe[:80] or "company"


def _normalize_depth(value: str) -> str:
    depth = (value or "").strip().lower()
    if depth in {"brief", "standard", "deep", "investment"}:
        return depth
    return DEFAULT_DEPTH


def _build_prompt(company: str, depth: str, request: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d")
    request_text = (request or "").strip()
    depth_profile = {
        "brief": "Keep it concise but useful (max ~700 words total). Prioritize top-line conclusions.",
        "standard": "Provide clear VC-style structure and practical takeaway bullets.",
        "deep": "Give a deep dive with a stronger focus on financial quality, growth sustainability, and risk concentration.",
        "investment": "Produce investment memo quality with explicit opportunities, risks, catalysts, and questions for diligence.",
    }
    requirement = depth_profile.get(depth, depth_profile["standard"])

    custom_request = ""
    if request_text:
        custom_request = (
            "\nUser request details:\n"
            f"{request_text}\n"
            "Please satisfy any explicit user constraints above while staying within the required scope below.\n"
        )

    return f"""You are a venture capital financial analyst specializing in public-company diligence.
Today is {now}.

Task: produce a detailed public-company financial analysis for "{company}".

Constraints:
- Use markdown with clear sections.
- If you are not confident about a specific figure, do not fabricate it.
- If exact numbers are unknown, return "Not available" for that item.
- Keep a professional investment-analysis tone.
- Include caveats when data is incomplete.
- Target depth: {requirement}

Please output in this section order:
1. Executive Summary
2. Company Snapshot
3. Business Quality and Competitive Position
4. Financial Snapshot (at least 5 years if available)
5. Valuation and Capital Efficiency
6. Catalysts and Risks (12 month lens)
7. Recommendation and follow-up diligence questions

Use the company symbol/name exactly as provided.
In Section 4 provide the following rows if available:
- Revenue (5 years)
- Net Income (5 years)
- Revenue growth trend (YoY where available)
- Net income growth trend (YoY where available)
- Operating margin trend (at least 3 years if available)
- Free cash flow trend (at least 3 years if available)
- Any material debt, leverage, or cash-flow risk signals

In Section 5 include at least these valuation/efficiency proxies when available:
- PE (TTM)
- PE (Forward, if disclosed)
- PS (TTM)
- EV/Revenue
- EV/EBITDA (if available)
- Operating cash flow trend and cash burn / retention signals

In Section 7 include:
- Bear case, base case, bull case (concise)
- 3 action-oriented next-step checks for the analyst

{custom_request}""".strip()


def _extract_text_from_response(payload: dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        raise RuntimeError("Invalid LLM payload")

    # Chat completion style
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message") or {}
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()

    # Some endpoints return plain text in output
    output = payload.get("output")
    if isinstance(output, str) and output.strip():
        return output.strip()
    if isinstance(output, dict):
        text = output.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()

    # API error text fallback
    if isinstance(payload, dict):
        msg = payload.get("message") or payload.get("error") or payload.get("detail")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()

    raise RuntimeError("LLM response format is empty or unsupported")


def _call_llm(prompt: str, depth: str, company: str) -> str:
    api_key = _llm_api_key()
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set XAI_API_KEY or GROK_API_KEY in environment before running this skill."
        )

    prompt_text = _build_prompt(company, depth, prompt)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    body = {
        "model": _llm_model(),
        "messages": [
            {
                "role": "system",
                "content": "You are a strict but practical venture-capital financial analyst.",
            },
            {
                "role": "user",
                "content": prompt_text,
            },
        ],
        "temperature": 0.2,
    }
    try:
        resp = requests.post(XAI_CHAT_URL, headers=headers, json=body, timeout=120)
        if resp.status_code >= 400:
            raise RuntimeError(f"LLM API error {resp.status_code}: {resp.text[:900]}")
        payload = resp.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("LLM returned non-json response") from exc

    return _extract_text_from_response(payload)


def generate_report(company: str, depth: str, request: str, output_dir: str | None = None) -> tuple[str, str]:
    company = (company or "").strip()
    if not company:
        raise RuntimeError("Company is required")

    depth = _normalize_depth(depth)
    request_text = (request or "").strip()
    report = _call_llm(request_text, depth, company)

    safe = _safe_filename(company)
    out_dir = os.path.normpath(output_dir or DEFAULT_OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    filename = f"{safe}_financial_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    path = os.path.join(out_dir, filename)

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Public Financial Analysis: {company}\n\n")
        f.write(f"**Depth**: {depth}\n")
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(report)

    return report, path


def main() -> int:
    parser = argparse.ArgumentParser(description="Public Financial Analysis")
    parser.add_argument("company", type=str, help="Ticker or company name")
    parser.add_argument("--depth", type=str, default=DEFAULT_DEPTH, choices=["brief", "standard", "deep", "investment"])
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--request", type=str, default="", help="Original user request text")

    args = parser.parse_args()

    try:
        report, path = generate_report(args.company, args.depth, args.request, output_dir=args.output)
        print(f"[public_financial_analysis] Saved to: {path}")
        print("\n[public_financial_analysis] REPORT_BEGIN\n")
        print(report)
        print("\n[public_financial_analysis] REPORT_END")
        return 0
    except Exception as e:
        print(f"[public_financial_analysis] generation failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
