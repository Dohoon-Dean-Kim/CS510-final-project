import json
from data_load import load_financebench
from preprocess import build_corpus, prepare_evaluation
from retrieve import FinanceRetriever

def error_analysis(output_file="error_analysis_log.txt"):
    financebench_data = load_financebench()
    all_chunks_text, chunk_metadata = build_corpus(financebench_data)
    queries, qrels = prepare_evaluation(financebench_data)
    
    retriever = FinanceRetriever(all_chunks_text, chunk_metadata, model_name="all-MiniLM-L6-v2")
    
    # Use 3M query as a sample
    sample_q_id = "financebench_id_03029" 
    if sample_q_id not in queries:
        # use the first available query
        sample_q_id = list(queries.keys())[0]
    query_text = queries[sample_q_id]
    expected_qrels = qrels[sample_q_id]
    print(f"\nAnalyzing Query: {query_text}")
    
    # Execute hybrid search
    hybrid_results = retriever.rrf(query_text, k_param=60, top_k=3)
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"Query: {query_text}\n")
        f.write("\n\n")
        f.write("Ground Truth\n")
        for qrel in expected_qrels:
            f.write(f"Doc: {qrel['doc_name']}\n")
            f.write(f"Text: {qrel['exact_text'][:500]}\n")
        f.write("\n\n")
        f.write("Hybrid Model Top-3 Retrieved Chunks\n")
        
        for rank, (doc_idx, score) in enumerate(hybrid_results.items(), 1):
            chunk_meta = chunk_metadata[doc_idx]
            chunk_text = all_chunks_text[doc_idx]
            f.write(f"\nRank {rank} (Score: {score:.4f})\n")
            f.write(f"Doc: {chunk_meta['doc_name']} (Page: {chunk_meta['page_num']})\n")
            f.write(f"Text: {chunk_text[:500]}\n")
            f.write("\n\n")
            
    print(f"\nAnalysis saved to {output_file}.")

if __name__ == "__main__":
    error_analysis()