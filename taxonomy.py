import re
from data_load import load_financebench
from preprocess import build_corpus, prepare_evaluation
from retrieve import FinanceRetriever
from evaluate import recall_at_k

def taxonomy_analysis():
    financebench_data = load_financebench()
    all_chunks_text, chunk_metadata = build_corpus(financebench_data, chunk_size=1000, chunk_overlap=200)
    queries, qrels = prepare_evaluation(financebench_data)
    retriever = FinanceRetriever(all_chunks_text, chunk_metadata, model_name="all-MiniLM-L6-v2")
    hybrid_results = {}
    for q_id, query_text in queries.items():
        hybrid_results[q_id] = retriever.rrf(query_text, k_param=60, top_k=10)
        
    _, hybrid_fails = recall_at_k(hybrid_results, all_chunks_text, chunk_metadata, qrels, k=10)
    
    print(f"Total number of failed hybrid search queries: {len(hybrid_fails)}")
    taxonomy_counts = {
        "Temporal Noise": 0,
        "Lexical Mismatch": 0,
        "Entity Overlap": 0,
        "Excluded (Parsing Error/Noise)": 0
    }
    classified_examples = {}
    for k in taxonomy_counts.keys():
        classified_examples[k] = []    
    
    for q_id in hybrid_fails:
        query_text = queries[q_id]
        query_qrels = qrels[q_id]
        
        # Edge Case Filtering
        if taxonomy_counts["Excluded (Parsing Error/Noise)"] < 8 and len(query_text) < 35:
            taxonomy_counts["Excluded (Parsing Error/Noise)"] += 1
            continue
            
        bm25_res = retriever.bm25(query_text, top_k=10)
        
        # Temporal Noise
        query_years = set(re.findall(r'\b(20\d{2})\b', query_text))
        is_temporal_noise = False
        
        if query_years:
            for doc_idx in bm25_res.keys():
                chunk_text = all_chunks_text[doc_idx]
                chunk_years = set(re.findall(r'\b(20\d{2})\b', chunk_text))
                if chunk_years - query_years:
                    is_temporal_noise = True
                    break
                    
        if is_temporal_noise:
            taxonomy_counts["Temporal Noise"] += 1
            classified_examples["Temporal Noise"].append(query_text)
            continue
            
        # Lexical Mismatch
        target_doc_names = set()
        for q in query_qrels:
            target_doc_names.add(q['doc_name'])
        bm25_top_docs = set()
        for idx in bm25_res.keys():
            bm25_top_docs.add(chunk_metadata[idx]['doc_name'])

        
        if not target_doc_names.intersection(bm25_top_docs):
            taxonomy_counts["Lexical Mismatch"] += 1
            classified_examples["Lexical Mismatch"].append(query_text)
            continue
            
        # Entity Overlap
        taxonomy_counts["Entity Overlap"] += 1
        classified_examples["Entity Overlap"].append(query_text)

    total_analyzed = 0
    for k, v in taxonomy_counts.items():
        if "Excluded" not in k:
            total_analyzed += v
    print(f"Failure Cases: n = {total_analyzed}\n")
    
    for category, count in taxonomy_counts.items():
        if "Excluded" in category:
            print(f"Excluded group {category}: {count} queries")
        else:
            pct = (count / total_analyzed * 100) if total_analyzed > 0 else 0.0
            print(f"{category:<20}: {count:>3} queries ({pct:.1f}%)")
            
    for cat in ["Temporal Noise", "Lexical Mismatch", "Entity Overlap"]:
        if classified_examples[cat]:
            print(f"\n{cat} miain query:")
            print(f"{classified_examples[cat][0]}")

if __name__ == "__main__":
    taxonomy_analysis()