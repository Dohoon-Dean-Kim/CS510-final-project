import re
import numpy as np
from data_load import load_financebench
from preprocess import build_corpus, prepare_evaluation
from retrieve import FinanceRetriever

def normalize_text(text):
    """
    Text normalization
    """
    return re.sub(r'\s+', '', text).lower()

def relevance(retrieved_chunk_idx, all_chunks_text, chunk_metadata_list, qrels_for_query):
    """
    Check chunck matches to ground truth
    Only Hit when doc_name is same and texts are overlapped
    """
    chunk_meta = chunk_metadata_list[retrieved_chunk_idx]
    chunk_text_norm = normalize_text(all_chunks_text[retrieved_chunk_idx])
    
    for qrel in qrels_for_query:
        if chunk_meta['doc_name'] == qrel['doc_name']:
            exact_text_norm = normalize_text(qrel.get('exact_text', ''))
            
            if exact_text_norm in chunk_text_norm or chunk_text_norm in exact_text_norm:
                return True
    return False

def recall_at_k(retrieved_results, all_chunks_text, chunk_metadata, qrels, k=10):
    """
    Calculate Recall@K
    """
    hits = 0
    total_queries = len(qrels)
    failed_queries = []
    
    for q_id, query_qrels in qrels.items():
        if q_id not in retrieved_results:
            failed_queries.append(q_id)
            continue
            
        top_k_docs = list(retrieved_results[q_id].keys())[:k]
        
        is_hit = False
        for doc_idx in top_k_docs:
            if relevance(doc_idx, all_chunks_text, chunk_metadata, query_qrels):
                is_hit = True
                break
                
        if is_hit:
            hits += 1
        else:
            failed_queries.append(q_id)
            
    recall = hits / total_queries if total_queries > 0 else 0
    return recall, failed_queries

if __name__ == "__main__":
    financebench_data = load_financebench()
    all_chunks_text, chunk_metadata = build_corpus(financebench_data)
    queries, qrels = prepare_evaluation(financebench_data)
    
    retriever = FinanceRetriever(all_chunks_text, chunk_metadata, model_name="all-MiniLM-L6-v2")

    bm25_results = {}
    dense_results = {}
    hybrid_results = {}
    for q_id, query_text in queries.items():
        bm25_results[q_id] = retriever.bm25(query_text, top_k=10)
        dense_results[q_id] = retriever.dense(query_text, top_k=10)
        hybrid_results[q_id] = retriever.rrf(query_text, k_param=60, top_k=10)
    
    # Evaluation
    k_val = 10
    bm25_recall, bm25_fails = recall_at_k(bm25_results, all_chunks_text, chunk_metadata, qrels, k=k_val)
    dense_recall, dense_fails = recall_at_k(dense_results, all_chunks_text, chunk_metadata, qrels, k=k_val)
    hybrid_recall, hybrid_fails = recall_at_k(hybrid_results, all_chunks_text, chunk_metadata, qrels, k=k_val)
    
    print("Quantitative Results")
    print(f"BM25 Recall@{k_val}:   {bm25_recall:.4f}")
    print(f"Dense Recall@{k_val}:  {dense_recall:.4f}")
    print(f"Hybrid Recall@{k_val}: {hybrid_recall:.4f}")
    
    print("\nError Analysis")
    print(f"Hybrid model failure query number: {len(hybrid_fails)}")
    if hybrid_fails:
        sample_fail_id = hybrid_fails[0]
        print(f"Sample Failed Query: {queries[sample_fail_id]}")