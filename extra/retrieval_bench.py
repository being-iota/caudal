"""
extra/retrieval_bench.py: Evaluation benchmark for guideline retrieval.
Compares BM25 vs TF-IDF vs Jaccard retrieval on 28 reviewer complaints.
Reports Recall@1, Recall@3, and MRR.
"""

import json
import math
import os
import re
import sys
from collections import Counter


def parse_guidelines(filepath):
    """Parse clauses from corpus/guidelines.md."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
        
    pattern = r"\*\*(G\d+\.\d+)\*\*\s+(.*?)(?=\n\n\*\*G\d+\.\d+\*\*|\Z)"
    matches = re.findall(pattern, text, re.DOTALL)
    
    clauses = {}
    for cid, body in matches:
        clean_body = " ".join(body.strip().split())
        clauses[cid] = clean_body
    return clauses


def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9_\-]+\b", text.lower())


class TFIDFRetriever:
    def __init__(self, documents):
        self.doc_ids = list(documents.keys())
        self.docs = [tokenize(documents[k]) for k in self.doc_ids]
        self.N = len(self.docs)
        self.df = Counter()
        for doc in self.docs:
            for token in set(doc):
                self.df[token] += 1
        self.idf = {t: math.log((self.N + 1) / (df + 1)) + 1 for t, df in self.df.items()}

    def score(self, query):
        q_tokens = tokenize(query)
        scores = []
        for doc in self.docs:
            doc_counts = Counter(doc)
            s = sum(doc_counts[t] * self.idf.get(t, 0) for t in q_tokens)
            # normalize by doc length
            s = s / (len(doc) + 1e-6)
            scores.append(s)
        return scores


class BM25Retriever:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.doc_ids = list(documents.keys())
        self.docs = [tokenize(documents[k]) for k in self.doc_ids]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / (self.N + 1e-6)
        self.k1 = k1
        self.b = b
        self.df = Counter()
        for doc in self.docs:
            for token in set(doc):
                self.df[token] += 1
        self.idf = {t: math.log((self.N - df + 0.5) / (df + 0.5) + 1.0) for t, df in self.df.items()}

    def score(self, query):
        q_tokens = tokenize(query)
        scores = []
        for doc in self.docs:
            doc_counts = Counter(doc)
            doc_len = len(doc)
            s = 0.0
            for t in q_tokens:
                if t in doc_counts:
                    tf = doc_counts[t]
                    idf = self.idf.get(t, 0.0)
                    denom = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
                    s += idf * ((tf * (self.k1 + 1)) / denom)
            scores.append(s)
        return scores


def evaluate_retriever(retriever, eval_set):
    r1_hits = 0
    r3_hits = 0
    reciprocal_ranks = []
    errors = []
    
    for item in eval_set:
        q = item["query"]
        target = item["clause"]
        scores = retriever.score(q)
        # Rank doc_ids by score descending
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        ranked_cids = [retriever.doc_ids[i] for i in ranked_indices]
        
        if target in ranked_cids:
            rank = ranked_cids.index(target) + 1
            reciprocal_ranks.append(1.0 / rank)
            if rank == 1:
                r1_hits += 1
            if rank <= 3:
                r3_hits += 1
            else:
                errors.append({
                    "query": q,
                    "target": target,
                    "predicted_top3": ranked_cids[:3],
                    "target_rank": rank
                })
        else:
            reciprocal_ranks.append(0.0)
            errors.append({
                "query": q,
                "target": target,
                "predicted_top3": ranked_cids[:3],
                "target_rank": -1
            })
            
    n = len(eval_set)
    return {
        "recall@1": r1_hits / n,
        "recall@3": r3_hits / n,
        "mrr": float(sum(reciprocal_ranks) / n),
        "total_queries": n,
        "errors": errors
    }


def main():
    guidelines_path = "corpus/guidelines.md"
    eval_path = "extra/eval_queries.json"
    
    clauses = parse_guidelines(guidelines_path)
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_set = json.load(f)
        
    print(f"Loaded {len(clauses)} guideline clauses and {len(eval_set)} evaluation queries.\n")
    
    bm25 = BM25Retriever(clauses)
    tfidf = TFIDFRetriever(clauses)
    
    bm25_metrics = evaluate_retriever(bm25, eval_set)
    tfidf_metrics = evaluate_retriever(tfidf, eval_set)
    
    print("=" * 60)
    print("Option B: Retrieval Benchmark Results (28 queries)")
    print("=" * 60)
    print(f"BM25:  Recall@1 = {bm25_metrics['recall@1']*100:.1f}% | Recall@3 = {bm25_metrics['recall@3']*100:.1f}% | MRR = {bm25_metrics['mrr']:.3f}")
    print(f"TF-IDF: Recall@1 = {tfidf_metrics['recall@1']*100:.1f}% | Recall@3 = {tfidf_metrics['recall@3']*100:.1f}% | MRR = {tfidf_metrics['mrr']:.3f}")
    
    print("\nError Analysis on BM25 (Queries outside Top 3):")
    for err in bm25_metrics["errors"]:
        print(f"- Query: \"{err['query']}\"")
        print(f"  Target: {err['target']} (Ranked #{err['target_rank']}) | Top-3 Predicted: {err['predicted_top3']}")
        

if __name__ == "__main__":
    main()
