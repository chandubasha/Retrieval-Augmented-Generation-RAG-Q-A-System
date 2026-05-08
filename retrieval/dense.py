import faiss   
import pickle  
import os
from sentence_transformers import SentenceTransformer  
import faiss as _faiss 
import numpy as np

EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2") 

class DenseRetriever:
    """
    DenseRetriever performs semantic search using vector similarity.
    It finds chunks that are meaning-wise similar to the query.
    """
 
    def __init__(self, index_dir="indexes"):
        """
        Load FAISS index, texts, metadata, and embedding model.
        This runs once when API server starts.
        """

        self.index_dir = index_dir
        self.index = faiss.read_index(
            os.path.join(index_dir, "faiss.index")
        )
        with open(os.path.join(index_dir, "texts.pkl"), "rb") as f:
            self.texts = pickle.load(f)
        with open(os.path.join(index_dir, "metas.pkl"), "rb") as f:
            self.metas = pickle.load(f)
        self.model = SentenceTransformer(EMBED_MODEL)

    def get_top_k(self, query, k=4, filters=None, queries=None):
        """
        Retrieve top-k most relevant text chunks.

        Inputs:
        - query   : user question
        - k       : number of chunks to return
        Output:
        - list of text chunks
        """

        if queries:
            results = []

            for q in queries:
                emb = self.model.encode(
                    [q], convert_to_numpy=True
                )

                _faiss.normalize_L2(emb)

                D, I = self.index.search(emb, k)

                for idx in I[0]:
                    if idx < len(self.texts):
                        results.append((idx, self.texts[idx]))

            seen = set()
            out = []

            for idx, text in results:
                if idx not in seen:
                    out.append(text)
                    seen.add(idx)
                if len(out) >= k:
                    break

            return out

        else:
            q_emb = self.model.encode(
                [query], convert_to_numpy=True
            )

            _faiss.normalize_L2(q_emb)

            D, I = self.index.search(q_emb, k)

            results = []

            for idx in I[0]:
                if idx < len(self.texts):
                    if filters:
                        meta = self.metas[idx]
                        ok = True
                        if 'source_contains' in filters and filters['source_contains']:
                            if filters['source_contains'].lower() not in meta.get('source', '').lower():
                                ok = False

                        if ok:
                            results.append(self.texts[idx])
                    else:
                        results.append(self.texts[idx])

            return results

if __name__ == "__main__":
    import sys

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    dr = DenseRetriever(index_dir="indexes")
    q = "what is the data?"
    print("Running demo query:\n", q)
    res = dr.get_top_k(q, k=4)

    print("num results:", len(res))
    for i, r in enumerate(res):
        print(f"--- result {i} ---")
        print(r[:200])
