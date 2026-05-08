from sentence_transformers import CrossEncoder
import os

MODEL = os.getenv(
    "RERANK_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

_ce = CrossEncoder(MODEL, device='cpu')


def re_rank(question: str, contexts: list, top_k: int = 4):
    """
    Re-rank retrieved contexts using a Cross-Encoder model.

    Purpose:
    - Improve answer quality
    - Select the most relevant chunks
    - Reduce hallucinations

    Inputs:
    - question : user query (string)
    - contexts : list of retrieved text chunks
    - top_k    : number of best chunks to return

    Output:
    - list of top_k re-ranked context strings
    """

    if not contexts:
        return []
    pairs = [[question, c] for c in contexts]
    scores = _ce.predict(pairs)
    scored = list(zip(contexts, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, s in scored[:top_k]]
