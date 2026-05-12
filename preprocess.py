import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from data_load import load_financebench

def build_corpus(dataset, chunk_size=1000, chunk_overlap=200):
    """
    Extract evidence_text_full_page from the dataset to build a corpus and perform chunking
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    all_chunks_text = []
    chunk_metadata = []
    seen_pages = set()
    
    for row in dataset:
        raw_evidence = row['evidence']
        if isinstance(raw_evidence, np.ndarray):
            raw_evidence = raw_evidence.tolist()
            
        if isinstance(raw_evidence, list):
            for item in raw_evidence:
                if isinstance(item, dict):
                    page_text = item.get('evidence_text_full_page', '')
                    doc_name = item.get('doc_name', row.get('doc_name', 'unknown'))
                    page_num = item.get('evidence_page_num', -1)
                    page_id = f"{doc_name}_page_{page_num}"
                    
                    if not page_text or page_id in seen_pages:
                        continue
                    
                    seen_pages.add(page_id)
                    chunks = text_splitter.split_text(page_text)
                    for i, chunk in enumerate(chunks):
                        chunk_id = f"{page_id}_chunk_{i}"
                        all_chunks_text.append(chunk)
                        chunk_metadata.append({
                            'chunk_id': chunk_id,
                            'doc_name': doc_name,
                            'page_num': page_num,
                            'company': row.get('company', '')
                        })

    print(f"Uniqe pages: {len(seen_pages)}")
    print(f"Chunks for indexing: {len(all_chunks_text)}")
    return all_chunks_text, chunk_metadata

def prepare_evaluation(dataset):
    """
    Extracting queries and ground truth for performance evaluation
    """
    queries = {}
    qrels = {}
    
    for row in dataset:
        q_id = str(row['financebench_id'])
        queries[q_id] = row['question']
        qrels[q_id] = []
        raw_evidence = row['evidence']
        
        if isinstance(raw_evidence, np.ndarray):
            raw_evidence = raw_evidence.tolist()
            
        if isinstance(raw_evidence, list):
            for item in raw_evidence:
                if isinstance(item, dict):
                    exact_evidence = item.get('evidence_text', '')
                    if exact_evidence:
                        qrels[q_id].append({
                            'doc_name': item.get('doc_name', row.get('doc_name', 'unknown')),
                            'exact_text': exact_evidence
                        })
                        
    print(f"{len(queries)} Queries extracted.")
    return queries, qrels

if __name__ == "__main__":
    dataset = load_financebench()
    chunks, metadata = build_corpus(dataset)
    queries, qrels = prepare_evaluation(dataset)

    print("\n--- Preprocess Inspection ---")
    print(f"Sample Chunk: {chunks[0][:200]}\n")
    print(f"Sample Metadata: {metadata[0]}\n")
    sample_q_id = list(queries.keys())[0]
    print(f"Sample Query - {sample_q_id}: {queries[sample_q_id]}\n")
    print(f"Sample Qrel - {sample_q_id}: {qrels[sample_q_id]}")