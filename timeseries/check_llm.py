"""Check the SAIA setup: key present, models available, one test call through SemPipes' LLM config.

    pixi run check-llm

The API key is read from .env and never printed.
"""

import json
import os
import sys
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()

key = os.environ.get("SAIA_API_KEY", "").strip()
base = os.environ.get("SAIA_API_BASE", "").strip().rstrip("/")
model = os.environ.get("SAIA_MODEL", "openai/glm-5.3")

if not key:
    sys.exit("SAIA_API_KEY is empty: open the file .env in the repo root and paste your key after 'SAIA_API_KEY='.")
if not base:
    sys.exit("SAIA_API_BASE is empty: set it to https://chat-ai.academiccloud.de/v1 in .env")
print(f"key found ({len(key)} characters), endpoint {base}, configured model {model}")

# 1) list models
request = urllib.request.Request(f"{base}/models", headers={"Authorization": f"Bearer {key}"})
try:
    with urllib.request.urlopen(request, timeout=30) as resp:
        models = sorted(m["id"] for m in json.load(resp)["data"])
except urllib.error.HTTPError as err:
    sys.exit(f"Listing models failed with HTTP {err.code} ({err.reason}). 401/403 means the key is wrong or not active yet.")
print(f"\n{len(models)} models available:\n  " + "\n  ".join(models))

wanted = model.split("/", 1)[1] if model.startswith("openai/") else model
if wanted not in models:
    coder = next((m for m in models if "coder" in m), models[0])
    sys.exit(f"\n'{wanted}' is NOT available for your key. Set SAIA_MODEL=openai/{coder} in .env and run again.")
print(f"\n'{wanted}' is available.")

# 2) one small code-generation call through the same path SemPipes uses
from saia_setup import configure_saia  # noqa: E402  pylint: disable=wrong-import-position
from sempipes.llm.llm import generate_python_code_from_messages  # noqa: E402  pylint: disable=wrong-import-position

configure_saia()
code = generate_python_code_from_messages(
    [{"role": "user", "content": "Write a Python function add(a, b) that returns a + b. Wrap it in ```python```."}]
)
print("\nTest call OK, the model answered:\n" + code)
print("\nAll good -> run:  pixi run ts-baselines")
