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

def decompose(question, max_subs=3):
    """
    Break a complex question into smaller sub-questions.

    Inputs:
    - question  : original user question
    - max_subs  : maximum number of sub-questions

    Output:
    - List of sub-question strings
    """
    prompt = (
        "Decompose the following complex question into 1-3 simpler sub-questions. "
        "Output as JSON array of strings.\n\n"
        f"Question: {question}\nOutput:"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "max_tokens": 200
    }

    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=20)
        r.raise_for_status()

        text = r.json().get("response", "[]")

        try:
            arr = json.loads(text)

            if isinstance(arr, list):
                return arr[:max_subs]

        except Exception:
    
            return [
                s.strip("- ")
                for s in text.splitlines()
                if s.strip()
            ]

    except Exception:

        return [question]

def aggregate_answers(sub_answers):
    """
    Combine multiple sub-question answers into one final answer.

    Input:
    - sub_answers : list of tuples (sub_question, answer)

    Output:
    - Single coherent final answer
    """

    combined_prompt = (
        "Combine the following sub-question answers into a concise final answer. "
        "Include citations if present.\n\n"
    )

    for q, a in sub_answers:
        combined_prompt += f"Sub-question: {q}\nAnswer: {a}\n\n"
    combined_prompt += "Final Answer:"

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": combined_prompt,
        "stream": False,
        "max_tokens": 400
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=20)
    r.raise_for_status()

    return r.json().get("response") or r.json().get("text") or ""
