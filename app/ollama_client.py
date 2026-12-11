import json

import requests

from app.config import env

OLLAMA_URL = env("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = env("OLLAMA_MODEL", "career-copilot-ft")


def check_ollama(model=None):
    """Returns (ok, message)."""
    model = model or OLLAMA_MODEL
    try:
        r = requests.get(OLLAMA_URL + "/api/tags", timeout=5)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
    except requests.exceptions.RequestException:
        return False, "Ollama is not running. Open the Ollama app and try again."
    if not any(n == model or n.startswith(model + ":") for n in names):
        return False, "Model '" + model + "' is not registered in Ollama."
    return True, "ready"


def stream_chat(messages, model=None, num_predict=1000):
    body = {
        "model": model or OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": num_predict},
    }
    with requests.post(OLLAMA_URL + "/api/chat", json=body, stream=True, timeout=900) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            piece = chunk.get("message", {}).get("content", "")
            if piece:
                yield piece
            if chunk.get("done"):
                break
