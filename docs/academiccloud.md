# AcademicCloud as LLM provider

SemPipes can send its LLM requests to the models GWDG hosts for AcademicCloud, the SAIA platform.
The wrapper lives in [`sempipes/llm/academiccloud.py`](../sempipes/llm/academiccloud.py).

## Setup

Request an API key through the [KISSKI LLM service](https://kisski.gwdg.de/services/infrastructure/software/apikeys).
Click "Book" and use the same email address as your AcademicCloud account.

Put the key in `.env` in the repository root:

```bash
ACADEMIC_CLOUD_API_KEY=<your-key>
```

SemPipes loads `.env` on import.
Never commit this file.

## Usage

```python
import sempipes
from sempipes import academiccloud_llm

sempipes.update_config(
    llm_for_code_generation=academiccloud_llm("qwen3-coder-next", temperature=0.0),
    llm_for_batch_processing=academiccloud_llm("qwen3-30b-a3b-instruct-2507", temperature=0.0),
)
```

Without a model name, `academiccloud_llm()` uses `mistral-large-4-1t-a52b`.
Keyword arguments go to `litellm.completion` unchanged,
for example `temperature`, `top_p`, `max_tokens` or `num_retries`.

`llm_for_code_generation` writes the operator code during `fit`.
`llm_for_batch_processing` handles operators that send one request per row:
`sem_augment`, and the LLM variants of `sem_fillna` and `sem_extract_features`.

## Available models

The models depend on your key.
To list them:

```python
from sempipes.llm.academiccloud import list_models

print(list_models())
```

In December 2026 the list included `qwen3-coder-next` (code), `qwen3.5-397b-a17b`,
`mistral-large-4-1t-a52b`, `glm-5.3`, `deepseek-v4.1-flash-1017` and `meta-llama-3.1-8b-instruct`.
The [GWDG model page](https://docs.ai.gwdg.de/en/user/ai-services/chat-ai/models/index.html)
gives context lengths and recommended sampling settings.
The external OpenAI and Anthropic models from the chat interface are not available through the API.

## Rate limits

New accounts get 1 request per second, 400 per hour and 800 per day.
SemPipes sends up to 20 batch requests at once by default, and an optimiser run with 24 trials
makes many code generation calls.
Both hit the limit fast, so for larger runs:

```python
sempipes.update_config(
    llm_for_code_generation=academiccloud_llm("qwen3-coder-next", temperature=0.0, num_retries=5),
    batch_size_for_batch_processing=1,
)
```

GWDG raises limits on request through support@gwdg.de.

## How it works

The SAIA API follows the OpenAI API, so the wrapper uses litellm's OpenAI provider
with the base URL `https://chat-ai.academiccloud.de/v1`.
`academiccloud_llm()` returns a normal SemPipes `LLM` config with the name prefix `academiccloud/`.
Before each request, `litellm_kwargs()` in the same module swaps that prefix for `openai/`,
adds the base URL and reads the key from `ACADEMIC_CLOUD_API_KEY`.
Gemini and OpenAI model names pass through unchanged.

The key never goes into the config.
The optimiser writes the full config into `colopro_*.json` trajectory files,
and the repository commits those.
