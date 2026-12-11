"""Lightweight Groq API client (vision, summary, and tool-calling chat) via requests."""
import base64
import json
import os
import requests

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"
FALLBACK_VISION_MODELS = [
    "qwen/qwen3.8-27b",
]

DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b"
FALLBACK_CHAT_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def has_groq():
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


def vision_model():
    return os.environ.get("GROQ_VISION_MODEL", "").strip() or DEFAULT_VISION_MODEL


def chat_model():
    return os.environ.get("GROQ_CHAT_MODEL", "").strip() or DEFAULT_CHAT_MODEL


def list_live_models():
    """Fetch currently active model IDs from Groq API."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return []
    resp = requests.get(
        GROQ_MODELS_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=15,
    )
    if resp.status_code >= 400:
        return []
    return [m.get("id", "") for m in resp.json().get("data", []) if m.get("id")]


def _vision_candidates():
    configured = os.environ.get("GROQ_VISION_MODEL", "").strip()
    candidates = [configured] if configured else []
    candidates.extend(FALLBACK_VISION_MODELS)
    return list(dict.fromkeys(c for c in candidates if c))


def _chat_candidates():
    configured = os.environ.get("GROQ_CHAT_MODEL", "").strip()
    candidates = [configured] if configured else []
    candidates.extend(FALLBACK_CHAT_MODELS)
    return list(dict.fromkeys(c for c in candidates if c))


def _post_chat(payload, timeout=60):
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    resp = requests.post(
        GROQ_CHAT_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Groq HTTP {resp.status_code}: {resp.text[:400]}")
    return resp.json()


def _post_with_model_fallback(candidates, build_payload, prefer_vision=False, timeout=60):
    last_err = None
    tried = set()
    for model in candidates:
        tried.add(model)
        try:
            return _post_chat(build_payload(model), timeout=timeout), model
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if "model_not_found" not in msg and "404" not in msg and "decommissioned" not in msg:
                raise

    # If hardcoded candidates failed with 404/decommissioned, discover live Groq models
    live = list_live_models()
    if prefer_vision:
        dynamic = [m for m in live if any(k in m.lower() for k in ("qwen", "vision", "vl")) and m not in tried]
    else:
        dynamic = [
            m for m in live
            if m not in tried and not any(k in m.lower() for k in ("whisper", "guard", "tts", "orpheus"))
        ]
    for model in dynamic[:4]:
        try:
            return _post_chat(build_payload(model), timeout=timeout), model
        except Exception as exc:
            last_err = exc
    raise last_err or RuntimeError("No working Groq model found.")


def analyse_batch(prompt_text, batch):
    """Analyze up to 3 frames in one Groq Vision call and return list of frame dicts."""
    content = [{"type": "text", "text": prompt_text}]
    for frame_index, offset_s, jpeg_bytes, _ in batch:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        content.append({"type": "text", "text": f"frame_index={frame_index}, offset_s={offset_s}"})
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })

    data, used_model = _post_with_model_fallback(
        _vision_candidates(),
        lambda model: {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        },
        prefer_vision=True,
    )
    raw_text = data["choices"][0]["message"]["content"]
    parsed = json.loads(raw_text)
    if isinstance(parsed, dict):
        items = parsed.get("frames") or parsed.get("results") or []
    elif isinstance(parsed, list):
        items = parsed
    else:
        items = []
    return items, used_model


def summarize(descriptions, location):
    """Generate a one-sentence scene summary using Groq."""
    context = "\n".join(descriptions[:40])
    data, used_model = _post_with_model_fallback(
        _chat_candidates(),
        lambda model: {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Write exactly one concise sentence summarizing only the visible events "
                        "in these security-drone frame descriptions. Do not infer identities, "
                        "intent, or events not stated."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Location: {location}\n\n{context}",
                },
            ],
            "temperature": 0.2,
        },
    )
    text = (data["choices"][0]["message"]["content"] or "").strip().strip('"')
    if not text:
        raise RuntimeError("Groq returned an empty summary.")
    return text, used_model


def chat_with_tools(system_prompt, user_prompt, tools, handlers, max_rounds=4):
    """Run an OpenAI-compatible tool-calling chat loop against Groq."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    chosen_model = None
    for _ in range(max_rounds):
        candidates = [chosen_model] if chosen_model else _chat_candidates()
        data, chosen_model = _post_with_model_fallback(
            candidates,
            lambda model: {
                "model": model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.2,
            },
        )
        msg = data["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return (msg.get("content") or "").strip()

        messages.append(msg)
        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                args = {}
            handler = handlers.get(fn_name)
            try:
                result = handler(**args) if handler else {"error": f"Unknown tool: {fn_name}"}
            except Exception as exc:
                result = {"error": str(exc)}
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(result, default=str)[:12000],
            })

    data = _post_chat({"model": chosen_model, "messages": messages, "temperature": 0.2})
    return (data["choices"][0]["message"].get("content") or "").strip()
