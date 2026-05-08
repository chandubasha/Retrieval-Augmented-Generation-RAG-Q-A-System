import os   
import pickle
import json
from sentence_transformers import SentenceTransformer 
import faiss  
from rank_bm25 import BM25Okapi
from utils.text import load_documents, chunk_text 

from dotenv import load_dotenv
load_dotenv() 

DOC_DIR = os.getenv("DOC_DIR", "data")

INDEX_DIR = os.getenv("INDEX_DIR", "indexes")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2") 
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 250))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
os.makedirs(INDEX_DIR, exist_ok=True)

def build_indexes():
    """
    This function builds:
    - FAISS dense vector index
    - BM25 sparse index
    - Metadata for each chunk

    Output files:
    - faiss.index
    - texts.pkl
    - metas.pkl
    - bm25.pkl
    - index_info.json
    """

    docs = load_documents(DOC_DIR)

    texts = [] 
    metas = []  

    for d in docs:

        chunks = chunk_text(
            d["text"],
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        for i, c in enumerate(chunks):
            texts.append(c)
            metas.append({
                "source": d["id"],
                "chunk_id": i       
            })

    model = SentenceTransformer(EMBED_MODEL)

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]  
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(INDEX_DIR, "faiss.index"))

    with open(os.path.join(INDEX_DIR, "texts.pkl"), "wb") as f:
        pickle.dump(texts, f)

    with open(os.path.join(INDEX_DIR, "metas.pkl"), "wb") as f:
        pickle.dump(metas, f)

    tokenized = [t.split() for t in texts]

    bm25 = BM25Okapi(tokenized)

    with open(os.path.join(INDEX_DIR, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)

    with open(os.path.join(INDEX_DIR, "index_info.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"num_chunks": len(texts)},
            f,
            indent=2
        )

    print("✅ Indexes built successfully in:", INDEX_DIR)

if __name__ == "__main__":
    build_indexes()
