import os, re, time, uuid
from datetime import datetime, timezone
import requests

URL = "https://api.groq.com/openai/v1/chat/completions"

def models():
    return [m.strip() for m in (os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                                os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")) if m and m.strip()]

def _redact(text, key):
    if key:
        text = text.replace(key, "***")
    return re.sub(r"gsk_[A-Za-z0-9]+", "gsk_***", text)

def call_llm(agent, system, prompt, json_mode=False, timeout=25):
    """Try each model in order. Returns (text or None, list of call-log rows, one per attempt)."""
    key = re.sub(r"\s+", "", os.getenv("GROQ_API_KEY") or "")
    rows = []
    for model in models():
        t0, status, err, text = time.time(), "ok", "", None
        try:
            if not key:
                raise RuntimeError("GROQ_API_KEY not set")
            body = {"model": model, "temperature": 0.2, "max_tokens": 2000,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
            if model.startswith("openai/gpt-oss"):
                body["reasoning_effort"] = "low"
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            r = requests.post(URL, json=body, timeout=timeout,
                              headers={"Authorization": f"Bearer {key}"})
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            text = r.json()["choices"][0]["message"]["content"]
            if not text or not text.strip():
                raise RuntimeError("empty response")
        except Exception as e:
            status, err, text = "failed", _redact(str(e), key)[:300], None
        rows.append({"call_id": f"{agent}_{uuid.uuid4().hex[:12]}",
                     "timestamp": datetime.now(timezone.utc),
                     "agent": agent, "model": model, "prompt": prompt[:4000],
                     "response": _redact(text or err, key)[:4000],
                     "latency_ms": int((time.time() - t0) * 1000), "status": status})
        if text:
            return text, rows
    return None, rows