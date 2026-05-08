from retrieval.dense import DenseRetriever
from retrieval.sparse import SparseRetriever

class HybridRetriever:
    """
    HybridRetriever combines:
    - Dense retrieval (semantic meaning)
    - Sparse retrieval (keyword matching)

    This improves accuracy and recall in RAG systems.
    """

    def __init__(self, dense: DenseRetriever, sparse: SparseRetriever, alpha=0.5):
        """
        Initialize hybrid retriever
        
        dense  : DenseRetriever instance
        sparse : SparseRetriever instance
        alpha  : weight parameter (currently unused, reserved for future scoring)
        """

        self.dense = dense
        self.sparse = sparse
        self.alpha = float(alpha)

    def get_top_k(self, query, k=4, filters=None, queries=None):
        """
        Retrieve top-k chunks using BOTH dense and sparse methods.

        Inputs:
        - query   : single user question
        - queries : list of expanded queries (for query expansion)
        - k       : number of results
        - filters : metadata filters (passed to dense)

        Output:
        - list of unique text chunks
        """
        if queries:
            pool = []        
            seen = set()     
            for q in queries:
                dense_list = self.dense.get_top_k(q, k=k, filters=filters)
                sparse_list = self.sparse.get_top_k(q, k=k, filters=filters)

                for item in dense_list + sparse_list:
                    if item not in seen:
                        pool.append(item)
                        seen.add(item)
                    if len(pool) >= k:
                        break

            return pool[:k]

        dense_list = self.dense.get_top_k(query, k=k * 2, filters=filters)
        sparse_list = self.sparse.get_top_k(query, k=k * 2, filters=filters)

        merged = []    
        seen = set()   
        for item in dense_list + sparse_list:
            if item not in seen:
                merged.append(item)
                seen.add(item)

            if len(merged) >= k:
                break
        return merged
