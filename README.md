**Advanced Local RAG Q&A System using FAISS and Ollama**

Overview:
This project implements a fully local Retrieval-Augmented Generation (RAG) Q&A system that answers questions over PDF documents using advanced retrieval patterns.
The solution demonstrates Dense, Sparse, Hybrid, Query Expansion, Re-ranking, Self-Query, and Multi-Hop retrieval, with FAISS for indexing and Ollama (Mistral) as the local LLM.

Structure:

rag_advanced/
│
├── preprocess.py              # PDF ingestion, chunking, FAISS & BM25 index creation
├── api_client.py              # Client used by RAGAS to call local API
├── api_server.py              # FastAPI backend exposing /ask endpoint
├── generator.py               # LLM prompt builder and Ollama integration
├── rag_eval.py                # Automated RAGAS evaluation script    
│
├── data/                      # Input documents (PDFs / text files)
│   ├── Review_of_Artificial_Intelligence_.pdf
│
├── indexes/                   # Generated vector & keyword indexes
│   ├── faiss.index
│   ├── bm25.pkl
│   ├── texts.pkl
│   ├── metas.pkl
│   └── index_info.json
│
├── retrieval/                 # Retrieval strategies (Advanced RAG patterns)
│   ├── __init__.py
│   ├── dense.py               # FAISS semantic retrieval
│   ├── sparse.py              # BM25 keyword retrieval
│   ├── hybrid.py              # Hybrid (FAISS + BM25)
│   ├── query_expansion.py     # Semantic query expansion
│   ├── reranker_crossencoder.py # Context re-ranking
│   ├── self_query.py          # Metadata-based self-query retriever
│   └── multihop.py            # Multi-hop question decomposition
│
├── utils/                     # Utility helpers
│   ├── __init__.py
│   ├── text.py                # PDF loading & chunking logic
│   └── logger.py              # Centralized logging
│
├── eval/
│   └── questions.json         # Ground-truth Q&A for RAGAS evaluation
│
├──  rag_metrics.json          # Latency & retrieval metrics   
│
├──  ragas_report.json         # Stores faithfulness & context_recall
├──  app.py                    # Streamlit UI for interactive testing
│
├── .env                       # Environment configuration template
├── requirements.txt           # Required dependencies
└── README.md                  # Project Explanation


Architecture Flow:

PDFs -> Chunking -> Embeddings -> FAISS / BM25
       |
User Query -> Retrieval Strategy -> Contexts
       |
LLM (Ollama) -> Answer + Sources
       |
RAGAS Evaluation (Faithfulness, Context Recall)


Input Data:
Input documents are PDF files placed inside the data/file. Each PDF is parsed page-wise and chunked.
{
  "text": "String",
  "source": "filename.pdf",
  "page": "page_number"
}

Setup Instructions:
1) Create Virtual Environment : python -m venv .venv
2) Install Dependencies : pip install -r requirements.txt
3) Configure Environment : cp .env
4) Build Indexes : python preprocess.py 
5) Start API Server : uvicorn api_server:app --reload
6) Using the API : http://localhost:8000/docs
{
  "question": "Ask a question?",
  "strategy": "Choose a Retrieval strategy",
  "top_k": Number
}
7) Retrieval Strategies:
Strategy	    Description
dense	           FAISS semantic search
sparse	           BM25 keyword search
hybrid	           Dense + Sparse
expanded	    Semantic query expansion
reranked	    Cross-encoder re-ranking
selfquery	    Metadata-aware retrieval
multihop	    Multi-step reasoning

8) Evaluation: python ragas_eval.py (Python 3.11 is required for LangChain and RAGAS support.)

MetriceEvaluation Metrics:
Faithfulness – How accurate the answer is
Context Recall – How well the system retrieved relevant content

Results are saved to rag_report.json 
Ex:
{
  "answer": "Artificial Intelligence is a field of computer science...",
  "sources": ["Review_of_Artificial_Intelligence_.pdf"],
  "retrieval_time": 0.41,
  "generation_time": 1.92,
  "strategy": "dense"
}

PDF Download Support:
The Streamlit UI allows downloading answers as PDF Includes question, answer, and sources.




