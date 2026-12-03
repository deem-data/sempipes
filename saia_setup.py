import os
from dotenv import load_dotenv
from sempipes import LLM, update_config


def configure_saia():
    load_dotenv()

    saia = LLM(
        name=os.environ.get("SAIA_MODEL", "openai/glm-5.3"),
        parameters={
            "api_key": os.environ["SAIA_API_KEY"],
            "api_base": os.environ["SAIA_API_BASE"],
        },
    )

    update_config(
        llm_for_code_generation=saia,
        llm_for_batch_processing=saia,
    )
