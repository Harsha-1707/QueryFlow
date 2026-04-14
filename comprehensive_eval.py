import os
import time
import pandas as pd
from rag_modules import RAGPipeline
from eval_metrics import RAGEvaluator
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
import json

# Sample Evaluation Dataset (Ground Truth)
EVAL_DATA = [
    {
        "dataset": "HR Policy (PDF)",
        "file": "data_files/jp-morgan-chase-code-of-conduct-policy.pdf",
        "questions": [
            {
                "question": "What are the rules regarding personal trading?",
                "ground_truth": "Personal trading must be pre-cleared and comply with the Firm's Personal Account Dealing Policy to avoid conflicts of interest, especially regarding material non-public information."
            },
            {
                "question": "What is the policy on gifts and entertainment?",
                "ground_truth": "Gifts and entertainment must be reasonable, not frequent, and not intended to influence business decisions. They must often be reported or pre-approved."
            }
        ]
    },
    {
        "dataset": "Global Tech HR Policy (TXT)",
        "file": "data_files/global_tech_hr_policy_2026.txt",
        "questions": [
            {
                "question": "What is the hybrid work model policy?",
                "ground_truth": "The policy requires employees to be in the office at least 3 days a week, with flexibility for the remaining 2 days."
            },
            {
                "question": "What are Class-A violations?",
                "ground_truth": "Class-A violations include severe breaches such as data theft, physical violence, or extreme harassment, which may lead to immediate termination."
            }
        ]
    }
]

def run_evaluation():
    print("🚀 Initializing QueryFlow Pro Evaluation Suite...")
    pipeline = RAGPipeline()
    evaluator = RAGEvaluator()
    
    results = []
    
    for entry in EVAL_DATA:
        dataset_name = entry["dataset"]
        file_path = entry["file"]
        
        if not os.path.exists(file_path):
            print(f"⚠️ Skipping {dataset_name}: File not found at {file_path}")
            continue
            
        print(f"\n📊 Evaluating Dataset: {dataset_name}")
        
        # Initialize pipeline for this dataset
        if file_path.endswith('.pdf'):
            loader = PyMuPDFLoader(file_path)
        else:
            loader = TextLoader(file_path)
            
        docs = loader.load()
        pipeline.initialize_vector_store(docs)
        
        for q_item in entry["questions"]:
            question = q_item["question"]
            ground_truth = q_item["ground_truth"]
            
            print(f"  ❓ Query: {question}")
            
            start_time = time.time()
            res = pipeline.query(question)
            latency = time.time() - start_time
            
            answer = res["answer"]
            confidence = res["confidence"]
            retrieved = res["retrieved_docs"]
            
            # Calculate metrics
            bleu = evaluator.calculate_bleu(ground_truth, answer)
            rouge = evaluator.calculate_rouge(ground_truth, answer)
            
            # Simple Hit Rate/MRR check (binary for this small sample)
            # Check if any retrieved doc actually contains keywords from the ground truth
            hit = any(any(word.lower() in doc.lower() for word in ground_truth.split() if len(word) > 4) for doc in retrieved)
            mrr = 1.0 if hit else 0.0
            
            results.append({
                "dataset": dataset_name,
                "question": question,
                "latency": latency,
                "confidence": confidence,
                "bleu": bleu,
                "rouge1": rouge['rouge1'],
                "rougeL": rouge['rougeL'],
                "mrr": mrr
            })
            
            print(f"    ✅ Latency: {latency:.2f}s | Confidence: {confidence*100:.1f}% | BLEU: {bleu:.4f}")

    # Aggregated Report
    df = pd.DataFrame(results)
    
    print("\n" + "="*50)
    print("🏆 FINAL EVALUATION REPORT")
    print("="*50)
    
    metrics = {
        "Avg Latency (s)": df["latency"].mean(),
        "Avg Confidence Score": df["confidence"].mean(),
        "Avg BLEU Score": df["bleu"].mean(),
        "Avg ROUGE-1": df["rouge1"].mean(),
        "Avg ROUGE-L": df["rougeL"].mean(),
        "Retrieval Hit Rate": df["mrr"].mean()
    }
    
    for metric, value in metrics.items():
        print(f"{metric:<25}: {value:.4f}")
        
    print("="*50)
    
    # Save to file
    df.to_csv("evaluation_results.csv", index=False)
    print(f"Detailed results saved to evaluation_results.csv")

if __name__ == "__main__":
    run_evaluation()
