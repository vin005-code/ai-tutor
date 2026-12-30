"""LLM call (Gemini through its OpenAI-compatible endpoint)."""
import os

import requests
from fastapi import HTTPException

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def model_name():
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def complete(system, prompt):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(500, "Set GEMINI_API_KEY in .env")
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, timeout=60, json={
            "model": model_name(), "temperature": 0.2,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]})
    except requests.RequestException as error:
        raise HTTPException(502, f"LLM unreachable: {type(error).__name__}")
    if not r.ok:
        raise HTTPException(502, f"LLM error {r.status_code}: {r.text[:200]}")
    return r.json()["choices"][0]["message"]["content"].strip()
