import json           
import time            
import os              
import re              

from datasets import Dataset   


from ragas import evaluate
from ragas.metrics import faithfulness, context_recall

from langchain_ollama import OllamaLLM, OllamaEmbeddings

from api_client import ask_local 
def clean_answer(answer: str) -> str:
    """
    Cleans noisy parts from the LLM answer.
    - Removes citations
    - Removes unwanted trailing names/text
    """
    answer = re.sub(r"Citations?:.*", "", answer, flags=re.I | re.S)


    answer = re.sub(r"\bMishra\b.*", "", answer, flags=re.I)

    return answer.strip()

EVAL_FILE = os.getenv("EVAL_FILE", "eval/questions.json")

REPORT = os.getenv("RAGAS_REPORT", "ragas_report.json")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

STRATEGIES = [
    "dense"
]

def load_eval_data():
    """
    Loads evaluation questions from JSON file.

    Expected format:
    [
      {
        "question": "...",
        "answer": "..."
      }
    ]
    """

    if not os.path.exists(EVAL_FILE):
        raise FileNotFoundError(
            "Create eval/questions.json like:\n"
            "[{\"question\": \"...\", \"answer\": \"...\"}]"
        )

    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def run_eval():

    print("🔹 Loading evaluation dataset...")
    eval_data = load_eval_data()

    print("🔹 Initializing Ollama LLM & embeddings...")

    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        temperature=0
    )
    embeddings = OllamaEmbeddings(
        model=OLLAMA_MODEL
    )

    dataset_rows = []   
    all_results = []    
  
    for item in eval_data:
        question = item["question"]
        ground_truth = item["answer"]
       
        for strategy in STRATEGIES:
            print(f"➡️ Strategy={strategy} | Q={question}")

            try:
                start = time.time()

                res = ask_local(
                    question,
                    strategy=strategy,
                    top_k=4
                )

                latency = time.time() - start 

            except Exception as e:
              
                print(f"⚠️ Skipping strategy={strategy} due to error: {e}")
                continue
            answer = clean_answer(res.get("answer", ""))

            raw_sources = res.get("sources", [])
            contexts = []

            for s in raw_sources:
                if isinstance(s, dict):
                    contexts.append(
                        s.get("text") or s.get("page_content", "")
                    )
                elif isinstance(s, str):
                    contexts.append(s)

            all_results.append({
                "question": question,
                "strategy": strategy,
                "answer": answer,
                "ground_truth": ground_truth,
                "latency_sec": round(latency, 2),
                "num_contexts": len(contexts)
            })

            dataset_rows.append({
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "reference": ground_truth
            })

    if not dataset_rows:
        print("❌ No successful responses collected. Check API server.")
        return

    dataset = Dataset.from_list(dataset_rows)

    print("🔹 Running RAGAS evaluation (local Ollama)...")
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            context_recall
        ],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False
    )

    print("\nRAGAS Evaluation Results")
    print(result.scores)

    final_report = {
        "metrics": result.scores,
        "results": all_results
    }

    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("\n📁 RAGAS report saved to:", REPORT)

if __name__ == "__main__":
    run_eval()
