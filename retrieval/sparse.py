import pickle 
import os
from rank_bm25 import BM25Okapi

class SparseRetriever:
    """
    SparseRetriever performs keyword-based search using BM25.
    It retrieves chunks based on exact word matches.
    """

    def __init__(self, index_dir="indexes"):
        """
        Load texts and BM25 index from disk.
        Runs once when the API server starts.
        """

        self.index_dir = index_dir

        with open(os.path.join(index_dir, "texts.pkl"), "rb") as f:
            self.texts = pickle.load(f)

        with open(os.path.join(index_dir, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)

        self.tokenized = [t.split() for t in self.texts]

    def get_top_k(self, query, k=4, filters=None):
        """
        Retrieve top-k chunks using keyword matching.

        Inputs:
        - query : user question
        - k     : number of chunks to return
        - filters : (not used here, kept for interface compatibility)

        Output:
        - list of text chunks
        """

        scores = self.bm25.get_scores(query.split())
        top_idx = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:k]

        return [self.texts[i] for i in top_idx]
