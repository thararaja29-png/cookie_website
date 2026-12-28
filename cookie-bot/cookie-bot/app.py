import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from google import genai

app = Flask(__name__)
BASE = Path(__file__).parent
MODEL = os.getenv("MODEL", "gemini-3.5-flash-lite")


def clean(history):
    """Keep only valid recent messages, so requests stay small."""
    if not isinstance(history, list):
        return []
    msgs = [
        {"role": m["role"], "content": m["content"][:500]}
        for m in history
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
        and m["content"].strip()
    ][-11:]
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/chat")
def chat():
    data = request.get_json(silent=True)
    msgs = clean(data.get("history") if isinstance(data, dict) else None)
    if not msgs or msgs[-1]["role"] != "user":
        return jsonify(reply="Please type a message."), 400
    try:
        client = genai.Client()  # reads GEMINI_API_KEY
        res = client.models.generate_content(
            model=MODEL,
            contents=[
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in msgs
            ],
            config={"system_instruction": (BASE / "prompt.txt").read_text(encoding="utf-8")},
        )
        reply = res.text
        return jsonify(reply=reply or "I'll check and confirm.")
    except Exception:
        app.logger.exception("Chat failed")
        return jsonify(reply="Sorry, I'm busy now. Try again in a minute or WhatsApp us at +91 8870336077."), 502


if __name__ == "__main__":
    app.run()
