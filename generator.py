import os
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from dotenv import load_dotenv
load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")


@retry(
    stop=stop_after_attempt(3),               
    wait=wait_exponential(multiplier=1, min=1, max=8) 
)
def _call_ollama(payload):
    """
    Sends a request to Ollama LLM API.
    Automatically retries if the request fails.
    """

    resp = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    resp.raise_for_status()
    return resp.json()


def build_prompt(contexts, question):
    """
    Creates a structured prompt for the LLM.
    """

    system = (
        "You are a helpful AI assistant.\n"
        "Answer the question using ONLY the provided contexts.\n"
        "If the answer is not present, say 'I don't know'.\n\n"
    )

    if not contexts:
        ctx = "No relevant context found.\n"
    else:
        ctx = ""
        for i, c in enumerate(contexts, start=1):
            ctx += f"[{i}] {c}\n\n"

    prompt = (
        system +
        "CONTEXTS:\n" +
        ctx +
        f"Question: {question}\n\n"
        "Answer (include citations like [1], [2]):\n"
    )

    return prompt


def generate_answer(contexts, question):
    """
    Generates the final answer using Ollama LLM.

    Steps:
    1. Build prompt
    2. Send prompt to Ollama
    3. Extract answer text
    """
    prompt = build_prompt(contexts, question)

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,          
        "max_tokens": 512,       
        "temperature": 0.2      
    }

    data = _call_ollama(payload)
    return data.get("response") or data.get("text") or ""
