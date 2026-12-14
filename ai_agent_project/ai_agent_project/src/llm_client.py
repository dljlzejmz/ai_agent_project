"""
llm_client.py
-------------
Thin factory for the real LLM client. Kept separate from agent.py so the
agent's tool-calling LOOP has zero dependency on which provider you use --
swap OpenAI for another OpenAI-compatible endpoint (Azure OpenAI, a local
Ollama/vLLM server exposing the OpenAI API shape, etc.) without touching
agent.py at all.
"""

import os


def get_openai_client():
    from openai import OpenAI  # imported lazily so tests don't need the package installed

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env, add your "
            "key, and load it (e.g. `export $(cat .env | xargs)` or python-dotenv)."
        )
    return OpenAI(api_key=api_key)
