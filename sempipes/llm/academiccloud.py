"""AcademicCloud (GWDG SAIA, https://docs.ai.gwdg.de) as an LLM provider for SemPipes.

The SAIA API is OpenAI-compatible, so requests go through litellm's OpenAI provider with a custom base URL.
The API key is read from the ACADEMIC_CLOUD_API_KEY environment variable (e.g. in .env) when a request is sent.

Usage:
    import sempipes
    from sempipes import academiccloud_llm

    sempipes.update_config(
        llm_for_code_generation=academiccloud_llm("qwen3-coder-next", temperature=0.0),
        llm_for_batch_processing=academiccloud_llm("qwen3-30b-a3b-instruct-2507", temperature=0.0),
    )
"""

import json
import os
import urllib.request

from sempipes.config import LLM

BASE_URL = "https://chat-ai.academiccloud.de/v1"
API_KEY_ENV_VAR = "ACADEMIC_CLOUD_API_KEY"
PROVIDER_PREFIX = "academiccloud/"
DEFAULT_MODEL = "mistral-large-4-1t-a52b"


def academiccloud_llm(model: str = DEFAULT_MODEL, **parameters) -> LLM:
    """An LLM config for a model hosted on AcademicCloud.

    `parameters` are passed on to litellm.completion, e.g. temperature, top_p, max_tokens or num_retries.
    New accounts are rate-limited (1 request/second, 400/hour), so consider num_retries and a small
    batch_size_for_batch_processing.
    """
    return LLM(name=PROVIDER_PREFIX + model, parameters=parameters)


def _api_key() -> str:
    api_key = os.environ.get(API_KEY_ENV_VAR)
    if not api_key:
        raise RuntimeError(f"Set {API_KEY_ENV_VAR} (e.g. in .env) to use AcademicCloud models.")
    return api_key


def litellm_kwargs(llm: LLM) -> dict:
    """Keyword arguments for litellm.completion / batch_completion for any configured LLM."""
    if not llm.name.startswith(PROVIDER_PREFIX):
        return { "model": llm.name, **llm.parameters }
    return {
        "model": "openai/" + llm.name.removeprefix(PROVIDER_PREFIX),
        "api_base": BASE_URL,
        "api_key": _api_key(),
        **llm.parameters,
    }


def list_models() -> list[str]:
    """IDs of the models available to your API key."""
    request = urllib.request.Request(
        f"{BASE_URL}/models", headers={"Authorization": f"Bearer {_api_key()}", "Accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return sorted(model["id"] for model in json.load(response)["data"])
