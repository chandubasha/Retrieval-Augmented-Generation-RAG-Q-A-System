import requests          
import os          
import json              
OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/generate"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "mistral"
)

def extract_filters(question):
    """
    Uses an LLM to extract simple metadata filters from a question.

    Example Input:
        "Explain AI from the 2023 research report"

    Example Output:
        {
            "source_contains": "report",
            "year": "2023"
        }

    If no filters are detected, returns an empty dictionary {}.
    """
    prompt = (
        "Extract simple filters from the question as a JSON object.\n"
        "Possible keys:\n"
        "- source_contains : substring of document filename\n"
        "- year            : 4-digit year (example: 2023)\n"
        "- section         : document section name\n"
        "If no filters apply, return {}.\n\n"
        f"Question: {question}\n"
        "Output JSON:"
    )
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "max_tokens": 200
    }

    try:

        r = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=12
        )
        r.raise_for_status()
        text = r.json().get("response", "{}")

        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data

        except Exception:
            return {}

    except Exception:
        return {}
