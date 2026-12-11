import time

import requests

from app.config import GEMINI_API_KEY, GEMINI_MODEL



def generate(prompt, system=None, temperature=0.2, max_tokens=1500):
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens
        },
    }

    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + GEMINI_MODEL + ":generateContent"
    )

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }

    wait = 10
    last_error = ""

    for attempt in range(6):
        try:
            r = requests.post(
                url,
                headers=headers,
                json=body,
                timeout=90
            )

        except requests.exceptions.RequestException as e:
            last_error = str(e)
            print("Network error:", last_error[:300])
            if attempt < 5:
                print("Retrying in", wait, "seconds...")
                time.sleep(wait)
                wait = min(wait * 2, 120)
            continue

        if r.ok:
            data = r.json()
            try:
                parts = data["candidates"][0]["content"]["parts"]
                return "".join(
                    p.get("text", "") for p in parts
                ).strip()
            except (KeyError, IndexError):
                raise RuntimeError(
                    "Gemini returned no usable text: " + str(data)[:500]
                )

        last_error = "HTTP " + str(r.status_code) + ": " + r.text[:500]

        print("Gemini API error:", last_error)

        if r.status_code not in (429, 500, 503):
            raise RuntimeError(last_error)

        if attempt < 5:
            print("Retrying in", wait, "seconds...")
            time.sleep(wait)
            wait = min(wait * 2, 120)

    raise RuntimeError(
        "Gemini failed after 6 attempts. Last error: " + last_error
    )
