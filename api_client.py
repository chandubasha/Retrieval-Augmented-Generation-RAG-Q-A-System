import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000/ask")


def ask_local(
    question: str,
    strategy: str = "dense",
    top_k: int = 4,
    timeout: int = 180
):
    """
    Calls the local FastAPI /ask endpoint and returns the response.

    Returns expected structure:
    {
        "answer": str,
        "sources": list[str],
        "retrieval_time": float,
        "generation_time": float
    }
    """

    payload = {
        "question": question,
        "strategy": strategy,
        "top_k": top_k
    }

    response = requests.post(API_URL, json=payload, timeout=timeout)
    response.raise_for_status()

    return response.json()
