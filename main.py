from data_load import load_financebench
from preprocess import build_corpus, prepare_evaluation
from retrieve import FinanceRetriever
from evaluate import recall_at_k
from experiments import alpha_ablation, chunk_size_ablation, hybrid_improvement, ndcg_at_k
from taxonomy import taxonomy_analysis
from error_analysis import error_analysis
import numpy as np
import time

def main_pipeline():
    financebench_data = load_financebench()

    # Hierarchical Chunking
    all_chunks_text, chunk_metadata = build_corpus(financebench_data, chunk_size=1000, chunk_overlap=200)
    queries, qrels = prepare_evaluation(financebench_data)
    n_queries = len(queries)

    # Indexing & Efficiency Analysis
    print("\nMeasuring Indexing Time")
    
    # BM25 Indexing
    start_bm25_idx = time.time()
    end_bm25_idx = time.time()
    bm25_idx_time = end_bm25_idx - start_bm25_idx

    # Dense Indexing
    start_dense_idx = time.time()
    retriever = FinanceRetriever(all_chunks_text, chunk_metadata, model_name="all-MiniLM-L6-v2")
    end_dense_idx = time.time()
    dense_idx_time = end_dense_idx - start_dense_idx
    print(f" BM25 Indexing Time: {bm25_idx_time:.4f}s")
    print(f" Dense Indexing Time: {dense_idx_time:.4f}s")

    # Performance & Search Latency
    print("\nBaseline Performance and Search Latency Evaluation")
    
    bm25_results, dense_results, rrf_results = {}, {}, {}
    
    
    dummy_query = "dummy query"
    _ = retriever.bm25(dummy_query, top_k=10)
    _ = retriever.dense(dummy_query, top_k=10)
    _ = retriever.rrf(dummy_query, k_param=60, top_k=10)

    t_bm25, t_dense, t_hybrid = 0, 0, 0
    for q_id, query_text in queries.items():
        # Hybrid (RRF)
        s = time.time()
        rrf_results[q_id] = retriever.rrf(query_text, k_param=60, top_k=10)
        t_hybrid += (time.time() - s)
    
    for q_id, query_text in queries.items():
        # BM25
        s = time.time()
        bm25_results[q_id] = retriever.bm25(query_text, top_k=10)
        t_bm25 += (time.time() - s)

    for q_id, query_text in queries.items():
        # Dense
        s = time.time()
        dense_results[q_id] = retriever.dense(query_text, top_k=10)
        t_dense += (time.time() - s)
    
    avg_b_lat = (t_bm25 / n_queries) * 1000
    avg_d_lat = (t_dense / n_queries) * 1000
    avg_h_lat = (t_hybrid / n_queries) * 1000

    # Metrics calculation
    b_recall, _ = recall_at_k(bm25_results, all_chunks_text, chunk_metadata, qrels, k=10)
    d_recall, _ = recall_at_k(dense_results, all_chunks_text, chunk_metadata, qrels, k=10)
    h_recall, _ = recall_at_k(rrf_results, all_chunks_text, chunk_metadata, qrels, k=10)

    b_ndcg = ndcg_at_k(bm25_results, all_chunks_text, chunk_metadata, qrels, k=10)
    d_ndcg = ndcg_at_k(dense_results, all_chunks_text, chunk_metadata, qrels, k=10)
    h_ndcg = ndcg_at_k(rrf_results, all_chunks_text, chunk_metadata, qrels, k=10)

    # Efficiency-Effectiveness Trade-off
    print(f"{'Model':<10} | {'Recall@10':<10} | {'nDCG@10':<10} | {'Latency':<15}")
    print(f"{'BM25':<10} | {b_recall:<10.4f} | {b_ndcg:<10.4f} | {avg_b_lat:.2f} ms/query")
    print(f"{'Dense':<10} | {d_recall:<10.4f} | {d_ndcg:<10.4f} | {avg_d_lat:.2f} ms/query")
    print(f"{'Hybrid':<10} | {h_recall:<10.4f} | {h_ndcg:<10.4f} | {avg_h_lat:.2f} ms/query")
    
    print("\nError Analysis")
    error_analysis()

    print("\nQualitative Analysis - Hybrid Success & Improvement Cases")
    hybrid_improvement(queries, qrels, retriever, all_chunks_text, chunk_metadata)

    print("\nTaxonomy of Retrieval Failures")
    taxonomy_analysis()

    print("\nAlpha Ablation Study")
    alpha_ablation(queries, qrels, retriever, all_chunks_text, chunk_metadata)

    print("\nChunk Size Ablation Study")
    chunk_size_ablation(financebench_data)

    print("Every expriments Done!")
    
if __name__ == "__main__":
    main_pipeline()