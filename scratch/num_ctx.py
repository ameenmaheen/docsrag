import json
import os
import uuid
from urllib.error import HTTPError
from urllib.request import Request, urlopen

# Works whether OLLAMA_URL is the server root or a full /api/... URL.
BASE = os.getenv("OLLAMA_URL", "http://localhost:11434").split("/api")[0].rstrip("/")
MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")


def run(num_ctx: int) -> None:
    """Send the same long prompt with a given context size."""
    prompt = (
        f"Run {uuid.uuid4()}. The secret code is MANGO-42.\n"  # unique start avoids cache reuse
        + "The sky was grey over the harbour. " * 600
        + "\nWhat is the secret code? If you cannot see it, say UNKNOWN."
    )
    body = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": num_ctx, "temperature": 0, "num_predict": 30},
    }
    request = Request(
        f"{BASE}/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=300) as response:
            data = json.load(response)
    except HTTPError as error:
        print(num_ctx, error.code, error.read().decode())
        return
    print(num_ctx, data.get("prompt_eval_count"), repr(data["response"]))


for size in (2048, 8192):
    run(size)