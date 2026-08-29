"""Qwen2.5-VL client (llama.cpp OpenAI-compatible). Fail-closed: callers decide
what a VLM outage means; nothing here fakes a verdict."""
import base64
import json
import re

import requests

from config import settings


def _b64(path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def chat(system: str, images: list, user_text: str,
         max_tokens: int = 400, temperature: float = 0.1) -> str:
    content = [{"type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + _b64(p)}}
               for p in images]
    content.append({"type": "text", "text": user_text})
    r = requests.post(
        f"{settings.vlm_base_url}/chat/completions",
        json={"model": settings.vlm_model, "temperature": temperature,
              "max_tokens": max_tokens,
              "messages": [{"role": "system", "content": system},
                           {"role": "user", "content": content}]},
        timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def chat_json(system: str, images: list, user_text: str) -> dict:
    text = chat(system, images, user_text)
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError(f"VLM returned no JSON: {text[:200]}")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])  # tolerate trailing chatter
    return obj
