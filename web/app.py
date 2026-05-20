"""Flask frontend that talks to the FastAPI inference service."""
from __future__ import annotations

import os

import requests
from flask import Flask, render_template, request

API_URL = os.environ.get("API_URL", "http://localhost:8000")
REQUEST_TIMEOUT = float(os.environ.get("API_TIMEOUT", "10"))

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html", result=None, text="", api_url=API_URL, error=None)


@app.post("/predict")
def predict():
    text = (request.form.get("text") or "").strip()
    if not text:
        return render_template(
            "index.html", result=None, text=text, api_url=API_URL, error="Please enter some text."
        )
    try:
        resp = requests.post(
            f"{API_URL}/predict", json={"text": text}, timeout=REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        result = resp.json()
        return render_template("index.html", result=result, text=text, api_url=API_URL, error=None)
    except requests.RequestException as exc:
        return render_template(
            "index.html",
            result=None,
            text=text,
            api_url=API_URL,
            error=f"Inference service unreachable: {exc}",
        )


@app.get("/health")
def health():
    return {"status": "ok", "api_url": API_URL}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
