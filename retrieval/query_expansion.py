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


def expand(question, n=4):
    """
    Generate multiple alternative search queries (paraphrases)
    for a given user question.

    Purpose:
    - Improve retrieval recall
    - Handle different wording of same meaning

    Inputs:
    - question : original user question (string)
    - n        : maximum number of expanded queries to return

    Output:
    - list of query strings
    """

    prompt = (
        "Generate a JSON array of short search queries/paraphrases for the user's question.\n"
        "Keep each item concise (5-8 words). Example output: [\"...\", \"...\"].\n\n"
        f"Question: {question}\n"
        "Output:\n"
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
            timeout=30
        )
        r.raise_for_status()

        text = r.json().get("response") or r.json().get("text") or ""
        try:
            arr = json.loads(text)

            if isinstance(arr, list):
                return [str(x).strip() for x in arr][:n]

        except:
            lines = [
                l.strip("-• ")
                for l in text.splitlines()
                if l.strip()
            ]

            return lines[:n] if lines else [question]

    except Exception:
        return [question]
