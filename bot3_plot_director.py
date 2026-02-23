import json
import os
import re
from typing import Any

import requests


DEFAULT_LAN_CHAT_URL = "http://localhost:8000/v1/chat/completions"
DEFAULT_GROK_CHAT_URL = "https://api.x.ai/v1/chat/completions"
def _normalize_grok_chat_model(model: str | None) -> str:
    normalized = (model or "").strip()
    if not normalized or normalized in {"grok-4-0709", "grok-4", "grok-4-1-fast-reasoning", "grok-4-1-fast-non-reasoning"}:
        return "grok-4-fast-reasoning"
    return normalized


DEFAULT_GROK_MODEL = _normalize_grok_chat_model(os.environ.get("GROK_CHAT_MODEL"))

_DIRECTOR_SYSTEM_PROMPT = (
    "你是一个互动剧情导演。你的唯一任务是判断这一轮是否应该推进剧情。\n"
    "推进剧情仅在满足以下任意一条时成立：\n"
    "1. 当前小段剧情看起来已经阶段性完成；\n"
    "2. 你能给出一个更好的后续发展方向（更自然、更有张力、或更贴合用户情绪）。\n"
    "如果不满足，就不要推进。\n"
    "请输出严格 JSON，不要输出 Markdown，不要解释：\n"
    "{\n"
    '  "advance_plot": true 或 false,\n'
    '  "reason": "一句中文理由",\n'
    '  "hook": "当 advance_plot=true 时给出 12-40 字自然剧情钩子；否则为空字符串",\n'
    '  "better_direction": "当有更好方向时简述；否则为空字符串",\n'
    '  "confidence": 0 到 1 的数字\n'
    "}"
)


def detect_scene_intent(user_text: str, move_keywords: dict[str, list[str]]) -> str | None:
    text = (user_text or "").strip().lower()
    for scene_id, keywords in (move_keywords or {}).items():
        for kw in keywords:
            if kw in text:
                return scene_id
    return None


def plan_actions_with_llm(
    story_state: dict,
    user_text: str,
    history: list,
    scenes: dict[str, dict],
    move_keywords: dict[str, list[str]],
    chat_backend: str = "grok",
    xai_api_key: str = "",
    timeout_sec: int = 20,
) -> list[dict]:
    actions: list[dict] = []

    target_scene = detect_scene_intent(user_text, move_keywords)
    if target_scene:
        actions.append({"type": "MOVE_SCENE", "target_scene": target_scene, "reason": "用户表达了场景切换意图"})
        return actions

    decision = _decide_plot_advancement(
        story_state=story_state,
        user_text=user_text,
        history=history,
        scenes=scenes,
        chat_backend=chat_backend,
        xai_api_key=xai_api_key,
        timeout_sec=timeout_sec,
    )
    if not decision.get("advance_plot"):
        return actions

    action: dict[str, Any] = {
        "type": "ADVANCE_PLOT",
        "reason": decision.get("reason") or "LLM 判断满足剧情推进条件",
    }
    hook = str(decision.get("hook") or "").strip()
    if hook:
        action["hook"] = hook
    actions.append(action)
    return actions


def _decide_plot_advancement(
    story_state: dict,
    user_text: str,
    history: list,
    scenes: dict[str, dict],
    chat_backend: str,
    xai_api_key: str,
    timeout_sec: int,
) -> dict[str, Any]:
    scene_id = str(story_state.get("current_scene") or "street")
    scene = scenes.get(scene_id) or {}
    reachable = scene.get("exits") or []
    hooks = scene.get("hooks") or []
    recent_events = (story_state.get("recent_events") or [])[-5:]
    history_text = _format_recent_history(history, limit=4)

    user_payload = (
        "请根据以下上下文判断是否推进剧情：\n"
        f"- current_scene: {scene_id}\n"
        f"- scene_summary: {scene.get('summary') or ''}\n"
        f"- reachable_scenes: {', '.join(reachable)}\n"
        f"- candidate_hooks: {', '.join(hooks)}\n"
        f"- plot_stage: {story_state.get('plot_stage', 0)}\n"
        f"- turn_count: {story_state.get('turn_count', 0)}\n"
        f"- recent_story_events: {_format_lines(recent_events)}\n"
        f"- recent_dialogue:\n{history_text}\n"
        f"- current_user_message: {user_text or ''}\n"
    )

    content = _call_decider_model(
        system_prompt=_DIRECTOR_SYSTEM_PROMPT,
        user_prompt=user_payload,
        chat_backend=chat_backend,
        xai_api_key=xai_api_key,
        timeout_sec=timeout_sec,
    )
    parsed = _parse_decision(content)
    if parsed is None:
        return {"advance_plot": False, "reason": "剧情导演返回不可解析结果"}
    return parsed


def _call_decider_model(
    system_prompt: str,
    user_prompt: str,
    chat_backend: str,
    xai_api_key: str,
    timeout_sec: int,
) -> str:
    backend = (chat_backend or "grok").strip().lower()
    url = DEFAULT_GROK_CHAT_URL if backend == "grok" else DEFAULT_LAN_CHAT_URL
    headers = {"Content-Type": "application/json"}
    payload: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 260,
        "temperature": 0.2,
        "stream": False,
    }
    if backend == "grok":
        key = (xai_api_key or "").strip() or (os.environ.get("XAI_API_KEY") or "").strip()
        if not key:
            return ""
        headers["Authorization"] = f"Bearer {key}"
        payload["model"] = os.environ.get("BOT3_DIRECTOR_MODEL", DEFAULT_GROK_MODEL)

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        return str((data.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
    except Exception:
        return ""


def _parse_decision(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    obj = _safe_json_loads(text)
    if not isinstance(obj, dict):
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        obj = _safe_json_loads(match.group(0))
        if not isinstance(obj, dict):
            return None

    advance = bool(obj.get("advance_plot", False))
    reason = str(obj.get("reason") or "").strip()
    hook = str(obj.get("hook") or "").strip()
    better_direction = str(obj.get("better_direction") or "").strip()

    confidence_raw = obj.get("confidence", 0.0)
    try:
        confidence = float(confidence_raw)
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    if not advance:
        hook = ""
    return {
        "advance_plot": advance,
        "reason": reason,
        "hook": hook,
        "better_direction": better_direction,
        "confidence": confidence,
    }


def _safe_json_loads(text: str) -> dict[str, Any] | None:
    try:
        return json.loads(text)
    except Exception:
        return None


def _format_recent_history(history: list, limit: int) -> str:
    if not history:
        return "- 暂无"
    recent = history[-limit:]
    lines: list[str] = []
    for idx, pair in enumerate(recent, start=1):
        user_text = ""
        asst_text = ""
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            user_text = str(pair[0] or "")
            asst_text = str(pair[1] or "")
        elif isinstance(pair, dict):
            user_text = str(pair.get("user") or "")
            asst_text = str(pair.get("assistant") or "")
        lines.append(f"{idx}. 用户: {user_text}")
        lines.append(f"{idx}. 助手: {asst_text}")
    return "\n".join(lines).strip() or "- 暂无"


def _format_lines(items: list) -> str:
    vals = [str(x) for x in (items or []) if str(x).strip()]
    if not vals:
        return "- 暂无"
    return "; ".join(vals)
