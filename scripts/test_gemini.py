import os
import requests
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GEMINI_API_KEY", "").strip()
model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

r = requests.post(
    "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent",
    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    json={"contents": [{"parts": [{"text": "Reply with exactly: ready"}]}]},
    timeout=30,
)
if r.ok:
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    print("[OK]   Gemini generation - model " + model + " replied: " + text[:40])
else:
    print("[FAIL] Gemini generation - " + model + " HTTP " + str(r.status_code) + " " + r.text[:300])
