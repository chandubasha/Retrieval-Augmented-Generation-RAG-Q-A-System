from utils.logger import get_logger   # Import custom logger utility
from generator import generate_answer   # Import answer generation logic (LLM call)
from retrieval.reranker_crossencoder import re_rank 
from retrieval.multihop import decompose as decompose_q, aggregate_answers
from retrieval.self_query import extract_filters
from retrieval.query_expansion import expand as expand_queries 
from retrieval.hybrid import HybridRetriever 
from retrieval.sparse import SparseRetriever 
from retrieval.dense import DenseRetriever
import os
import time
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel 
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv() 

app = FastAPI(title="Local RAG API")

logger = get_logger("api_server")
INDEX_DIR = os.getenv("INDEX_DIR", "indexes")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

DENSE = DenseRetriever(index_dir=INDEX_DIR)    
SPARSE = SparseRetriever(index_dir=INDEX_DIR)  
HYBRID = HybridRetriever(dense=DENSE, sparse=SPARSE)  

METRICS_FILE = "rag_metrics.json" 

class AskRequest(BaseModel):
    question: str                       
    strategy: Optional[str] = "dense"  
    top_k: Optional[int] = 4            
class AskResponse(BaseModel):
    answer: str                   
    sources: List[str]                
    retrieval_time: float               
    generation_time: float              
    strategy: str                       


def record_metric(entry):
    metrics = []

    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            try:
                metrics = json.load(f)
            except:
                metrics = []

    metrics.append(entry)

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def get_filename_from_context(ctx):
    try:
        if ctx in DENSE.texts:
            return DENSE.metas[DENSE.texts.index(ctx)].get("source", "Unknown")

        elif ctx in SPARSE.texts:
            return SPARSE.metas[SPARSE.texts.index(ctx)].get("source", "Unknown")

        else:
            return "Unknown"
    except Exception:
        return "Unknown"

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):

    question = req.question
    strategy = req.strategy or "dense"
    top_k = req.top_k or 4

    start_all = time.time()

    t0 = time.time()
    contexts = []

    try:
    
        if strategy == "dense":
            contexts = DENSE.get_top_k(question, k=top_k)
        
        elif strategy == "sparse":
            contexts = SPARSE.get_top_k(question, k=top_k)

        elif strategy == "hybrid":
            contexts = HYBRID.get_top_k(question, k=top_k)

        elif strategy == "expanded":
            qs = expand_queries(
                question,
                n=int(os.getenv("QUERY_EXPANSION_COUNT", 3))
            )
            contexts = HYBRID.get_top_k(query=None, k=top_k, queries=qs)

        elif strategy == "selfquery":
            try:
                raw_filters = extract_filters(question)
                filters = {}

                if isinstance(raw_filters, dict):
                    val = raw_filters.get("source_contains")
                    if isinstance(val, str) and val.strip():
                        filters["source_contains"] = val.strip()

                contexts = HYBRID.get_top_k(
                    question,
                    k=top_k,
                    filters=filters if filters else None
                )

                if not contexts:
                    contexts = DENSE.get_top_k(question, k=top_k)

            except Exception as e:
                logger.warning(f"Selfquery failed, fallback to dense: {e}")
                contexts = DENSE.get_top_k(question, k=top_k)

        elif strategy in ["reranked", "rerank"]:
            candidates = HYBRID.get_top_k(question, k=max(top_k * 3, 5))
            try:
                contexts = re_rank(question, candidates, top_k)
            except Exception as e:
                logger.warning(f"Rerank failed: {e}")
                contexts = candidates[:top_k]

        elif strategy == "multihop":
            try:
                subs = decompose_q(question)
                if not subs:
                    subs = [question]
            except Exception as e:
                logger.warning(f"Multihop decomposition failed: {e}")
                subs = [question]

            sub_answers = []
            total_ctxs = []

            for sq in subs:
                try:
                    c = HYBRID.get_top_k(sq, k=max(2, top_k // 2))

        
                    try:
                        c = re_rank(sq, c, top_k=min(len(c), top_k))
                    except Exception:
                        pass

                    a = generate_answer(c, sq)
                    sub_answers.append((sq, a))
                    total_ctxs.extend(c)

                except Exception as e:
                    logger.warning(f"Sub-question failed: {sq} Error: {e}")

            try:
                final = aggregate_answers(sub_answers)
            except Exception as e:
                logger.warning(f"Aggregate answers failed: {e}")
                final = " ".join([a for _, a in sub_answers])

            retrieval_time = time.time() - t0
            generation_time = 0.0

            record_metric({
                "question": question,
                "strategy": strategy,
                "retrieval_time": retrieval_time,
                "generation_time": generation_time,
                "total_time": time.time() - start_all,
                "num_contexts": len(total_ctxs),
                "timestamp": time.time()
            })

            sources = [
                get_filename_from_context(c)
                for c in total_ctxs[:top_k]
            ]

            return AskResponse(
                answer=final,
                sources=sources,
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                strategy=strategy
            )


        else:
            contexts = DENSE.get_top_k(question, k=top_k)

    except Exception as e:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail=str(e))

    retrieval_time = time.time() - t0

    t1 = time.time()
    try:
        answer = generate_answer(contexts, question)
    except Exception as e:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=str(e))
    generation_time = time.time() - t1

    record_metric({
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "strategy": strategy,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
        "total_time": time.time() - start_all,
        "num_contexts": len(contexts),
        "timestamp": time.time()
    })

    logger.info(f"Handled question (strategy={strategy})")

    sources = [get_filename_from_context(c) for c in contexts]

    return AskResponse(
        answer=answer,
        sources=sources,
        retrieval_time=retrieval_time,
        generation_time=generation_time,
        strategy=strategy
    )

@app.get("/metrics")
def metrics():
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []
