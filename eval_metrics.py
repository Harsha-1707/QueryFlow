import nltk
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Ensure required NLTK data is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class RAGEvaluator:
    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        self.smoothie = SmoothingFunction().method4

    def calculate_bleu(self, reference, candidate):
        ref_tokens = [reference.split()]
        cand_tokens = candidate.split()
        return sentence_bleu(ref_tokens, cand_tokens, smoothing_function=self.smoothie)

    def calculate_rouge(self, reference, candidate):
        scores = self.scorer.score(reference, candidate)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }

    def calculate_mrr(self, relevant_docs, retrieved_docs):
        """
        Calculate Mean Reciprocal Rank.
        relevant_docs: list of gold standard doc contents or identifiers
        retrieved_docs: list of retrieved doc contents or identifiers
        """
        for i, doc in enumerate(retrieved_docs):
            if any(rel in doc for rel in relevant_docs):
                return 1 / (i + 1)
        return 0

if __name__ == "__main__":
    evaluator = RAGEvaluator()
    ref = "The code of conduct applies to all employees."
    cand = "The code applies to everyone at the company."
    
    print(f"BLEU: {evaluator.calculate_bleu(ref, cand):.4f}")
    print(f"ROUGE: {evaluator.calculate_rouge(ref, cand)}")
    
    rel_docs = ["employees must follow code"]
    ret_docs = ["other stuff", "employees must follow code", "more stuff"]
    print(f"MRR: {evaluator.calculate_mrr(rel_docs, ret_docs):.4f}")
