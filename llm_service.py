
"""
Reusable LLM service for the Agentic Resume Matching System.

Supports local Ollama and optional OpenAI models.
"""

from functools import lru_cache

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from config import Config


@lru_cache(maxsize=1)
def get_llm():
    """Initialize and return the configured language model."""

    provider = Config.LLM_PROVIDER.strip().lower()

    if provider == "ollama":
        return ChatOllama(
            model=Config.OLLAMA_MODEL,
            base_url=Config.OLLAMA_BASE_URL,
            temperature=Config.LLM_TEMPERATURE,
        )

    if provider == "openai":

        if not Config.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is missing from the .env file."
            )

        return ChatOpenAI(
            model=Config.OPENAI_MODEL,
            api_key=Config.OPENAI_API_KEY,
            temperature=Config.LLM_TEMPERATURE,
        )

    raise ValueError(
        f"Unsupported LLM provider: {provider}"
    )


def generate_response(prompt: str) -> str:
    """Generate a text response from the configured LLM."""

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    llm = get_llm()
    response = llm.invoke(prompt)

    return str(response.content)


if __name__ == "__main__":

    print(f"LLM Provider: {Config.LLM_PROVIDER}")
    print(f"Model: {Config.OLLAMA_MODEL}")

    response = generate_response(
        "Explain LangGraph in one short sentence."
    )

    print("\nLLM Response:")
    print(response)
