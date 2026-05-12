import numpy as np
import matplotlib.pyplot as plt
import math
from evaluate import relevance, recall_at_k
from preprocess import build_corpus, prepare_evaluation
from retrieve import FinanceRetriever

def ndcg_at_k(retrieved_results, all_chunks_text, chunk_metadata, qrels, k=10):
    """
    Caculate Normalized Discounted Cumulative Gain
    """
    total_ndcg = 0.0
    total_queries = len(qrels)
    
    for q_id, query_qrels in qrels.items():
        if q_id not in retrieved_results:
            continue
            
        total_relevant_chunks = 0
        for doc_idx in range(len(chunk_metadata)):
            if relevance(doc_idx, all_chunks_text, chunk_metadata, query_qrels):
                total_relevant_chunks += 1
                
        if total_relevant_chunks == 0:
            continue
            
        # IDCG
        idcg = 0.0
        for i in range(min(k, total_relevant_chunks)):
            idcg += 1.0 / math.log2((i + 1) + 1)
            
        # Calculate DCG
        top_k_docs = list(retrieved_results[q_id].keys())[:k]
        dcg = 0.0
        
        for rank, doc_idx in enumerate(top_k_docs):
            if relevance(doc_idx, all_chunks_text, chunk_metadata, query_qrels):
                dcg += 1.0 / math.log2((rank + 1) + 1)
                
        # Normalization
        total_ndcg += (dcg / idcg)
        
    return total_ndcg / total_queries if total_queries > 0 else 0

def alpha_ablation(queries, qrels, retriever, all_chunks_text, chunk_metadata):
    """
    Changes in Recall@10 and NDCG@10 performance as the alpha value (0.0–1.0) varies
    """
    alphas = np.linspace(0, 1, 11) # 0.0, 0.1, ... 1.0
    recall_perf, ndcg_perf = [], []

    for alpha in alphas:
        hybrid_results = {}
        for q_id, query_text in queries.items():
            hybrid_results[q_id] = retriever.weighted_hybrid(query_text, alpha=alpha, top_k=10)
        
        recall, _ = recall_at_k(hybrid_results, all_chunks_text, chunk_metadata, qrels, k=10)
        ndcg = ndcg_at_k(hybrid_results, all_chunks_text, chunk_metadata, qrels, k=10)
        
        recall_perf.append(recall)
        ndcg_perf.append(ndcg)
        print(f"Alpha {alpha:.1f} -> Recall@10: {recall:.4f} | NDCG@10: {ndcg:.4f}")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    color_recall = 'tab:blue'
    ax1.set_xlabel('Alpha (Weight for Dense Model)', fontsize=12)
    ax1.set_ylabel('Recall@10', color=color_recall, fontsize=12)
    ax1.plot(alphas, recall_perf, marker='s', color=color_recall, alpha=0.8, label='Recall@10')
    ax1.tick_params(axis='y', labelcolor=color_recall)

    ax2 = ax1.twinx() 
    color_ndcg = 'tab:red'
    ax2.set_ylabel('NDCG@10', color=color_ndcg, fontsize=12)
    ax2.plot(alphas, ndcg_perf, marker='o', color=color_ndcg, linewidth=2, label='NDCG@10')
    ax2.tick_params(axis='y', labelcolor=color_ndcg)

    plt.title('Hybrid Retrieval Performance across Alpha Values', fontsize=14, fontweight='bold')
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.15), ncol=2)
    ax1.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    plt.show()

def chunk_size_ablation(financebench_data):
    """
    Comparison of Dense Retriever Performance Based on Changes in Chunk Size
    """
    chunk_sizes = [500, 1000, 1500, 2000]
    recalls = []
    queries, qrels = prepare_evaluation(financebench_data)
    for size in chunk_sizes:
        overlap = size // 5
        chunks, metadata = build_corpus(financebench_data, chunk_size=size, chunk_overlap=overlap)
        temp_retriever = FinanceRetriever(chunks, metadata, model_name="all-MiniLM-L6-v2")
        dense_results = {}
        
        for q_id, query_text in queries.items():
            dense_results[q_id] = temp_retriever.dense(query_text, top_k=10)
            
        recall, _ = recall_at_k(dense_results, chunks, metadata, qrels, k=10)
        recalls.append(recall)
        print(f"Chunk Size {size} -> Recall@10: {recall:.4f}")

    plt.figure(figsize=(8, 5))
    plt.plot(chunk_sizes, recalls, marker='D', color='green', linestyle='-', linewidth=2)
    plt.xlabel('Chunk Size (Characters)')
    plt.ylabel('Recall@10 (Dense Model)')
    plt.title('Impact of Document Chunk Size on Retrieval Performance')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(chunk_sizes)
    plt.tight_layout()
    plt.show()

def hybrid_improvement(queries, qrels, retriever, all_chunks_text, chunk_metadata):
    """
    Find best improvement cases
    """
    best_newly_found = None
    best_rank_improved = None
    max_rank_gain = 0
    best_new_rank = float('inf')
    
    for q_id, query_text in queries.items():
        query_qrels = qrels[q_id]
        bm25_res = retriever.bm25(query_text, top_k=50)
        dense_res = retriever.dense(query_text, top_k=50)
        hybrid_res = retriever.rrf(query_text, k_param=60, top_k=50)
        
        # Correct rank tracking
        def get_rank(results):
            for rank, doc_idx in enumerate(results.keys()):
                if relevance(doc_idx, all_chunks_text, chunk_metadata, query_qrels):
                    return rank + 1
            return None
        dense_rank = get_rank(dense_res)
        hybrid_rank = get_rank(hybrid_res)

        if hybrid_rank is not None and hybrid_rank <= 10:
            target_chunk_idx = list(hybrid_res.keys())[hybrid_rank-1]
            snippet = all_chunks_text[target_chunk_idx][:300].replace('\n', ' ')
            
            # The Dense model ranked outside the top 50, but the Hybrid model performed well
            if dense_rank is None:
                if hybrid_rank < best_new_rank:
                    best_new_rank = hybrid_rank
                    best_newly_found = {
                        "query": query_text,
                        "hybrid_rank": hybrid_rank,
                        "snippet": snippet
                    }
            # Rank has risen significantly in Hybrid
            elif hybrid_rank < dense_rank:
                gain = dense_rank - hybrid_rank
                if gain > max_rank_gain:
                    max_rank_gain = gain
                    best_rank_improved = {
                        "query": query_text,
                        "dense_rank": dense_rank,
                        "hybrid_rank": hybrid_rank,
                        "gain": gain,
                        "snippet": snippet
                    }
                    
    if best_newly_found:
        print("\nHybrid Success Case 1: out of Top-50 -> Top-10")
        print(f"Query: {best_newly_found['query']}")
        print(f"Dense [outside the top 50] -> Hybrid {best_newly_found['hybrid_rank']}")
        print(f"{best_newly_found['snippet']}")
        
    if best_rank_improved:
        print("\nHybrid Success Case 2: Rank Improvement")
        print(f"Query: {best_rank_improved['query']}")
        print(f"Dense {best_rank_improved['dense_rank']} -> Hybrid {best_rank_improved['hybrid_rank']}")
        print(f"{best_rank_improved['snippet']}")
        
    if not best_newly_found and not best_rank_improved:
        print("Unable to find any significant improvements")
    
    return best_newly_found, best_rank_improved