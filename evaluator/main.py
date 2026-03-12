from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    context_precision,
    context_recall,
)

import os
import requests
import time

# RAG API Endpoint for evaluation
API_URL = os.getenv("RAG_API_URL", "http://backend:8000/api/chat/")

# Simple Dataset based on the PDFs (A.OTHAIM MARKET, The Little Prince, Future of Trash)
EVAL_DATASET = [
    {
        "question": "What is the primary activity of Abdullah Al Othaim Markets Company?",
        "ground_truth": "The primary activity of Abdullah Al Othaim Markets Company is wholesale and retail trade in food supplies, electronics, and household equipment through its branches.",
    },
    {
        "question": "How many branches did Abdullah Al Othaim Markets Company open in 2022?",
        "ground_truth": "The company opened 45 new branches in 2022.",
    },
    {
        "question": "What does the narrator draw in the first chapter of The Little Prince?",
        "ground_truth": "The narrator draws a boa constrictor digesting an elephant, which adults mistake for a hat.",
    },
    {
        "question": "Why did the Little Prince leave his planet?",
        "ground_truth": "He left his planet because he was hurt by the vain and demanding behavior of his beloved rose.",
    },
    {
        "question": "What is the secret the fox tells the Little Prince?",
        "ground_truth": "The secret is: 'It is only with the heart that one can see rightly; what is essential is invisible to the eye.'",
    },
    {
        "question": "What are the key benefits of underground waste containerization systems?",
        "ground_truth": "Key benefits include improved aesthetics, reduced odors, deterrence of pests and rodents, and freeing up public space as mentioned in the Future of Trash report.",
    },
    {
        "question": "How does sensor technology improve waste management according to the Future of Trash?",
        "ground_truth": "Sensor technology allows for real-time monitoring of fill levels, which optimizes route planning for collection vehicles, reducing emissions and operational costs.",
    }
]

EVAL_DATASET = EVAL_DATASET[1:3]  # test

def get_rag_response(question):
    print(f"Querying backend for: '{question}'")
    try:
        response = requests.post(API_URL, json={"message": question}, timeout=300)
        response.raise_for_status()
        data = response.json()
        
        answer = data.get("message", "")
        citations = data.get("citations", [])
        contexts = []
        contexts = [c["chunk_text"] for c in citations if c.get("chunk_text")]
        
        # Ragas requires contexts to be a list of strings
        if not contexts:
             contexts = ["No context retrieved."]
             
        return answer, contexts
    except Exception as e:
        print(f"Error querying API: {e}")
        return "Error fetching response", [""]

def main():
    print("Preparing dataset for Ragas evaluation...")
    data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }

    # Fetch answers and contexts from the RAG system
    for item in EVAL_DATASET:
        question = item["question"]
        data["question"].append(question)
        data["ground_truth"].append(item["ground_truth"])
        
        # Get generated answer and retrieved contexts
        answer, contexts = get_rag_response(question)
        data["answer"].append(answer)
        data["contexts"].append(contexts)
        
        # Be nice to the API
        time.sleep(2)

    dataset = Dataset.from_dict(data)

    print("Evaluating using Ragas...")
    
    # Setup Ollama LLM and Embeddings from env vars
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
    OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen3.5:4b")
    OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text-v2-moe")

    from langchain_community.chat_models import ChatOllama
    from langchain_community.embeddings import OllamaEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    evaluator_llm = LangchainLLMWrapper(ChatOllama(model=OLLAMA_LLM_MODEL, base_url=OLLAMA_HOST))
    evaluator_embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url=OLLAMA_HOST))

    # Evaluate dataset using the metrics
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            context_precision,
            context_recall,
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    print("\nEvaluation Results:")
    print(result)
    
if __name__ == "__main__":
    main()
