import re
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

def tokenize(text):
    """
    Alphanumeric tokenization for financial documents (handles hyphens, etc.)
    """
    return re.findall(r'[a-zA-Z0-9\-]+', text.lower())

class FinanceRetriever:
    def __init__(self, all_chunks_text, chunk_metadata, model_name="all-MiniLM-L6-v2"):
        """
        Initialize both Sparse and Dense Retrievers
        """
        self.all_chunks_text = all_chunks_text
        self.chunk_metadata = chunk_metadata
        
        # Build BM25 Index
        tokenized_corpus = [tokenize(doc) for doc in all_chunks_text]
        self.bm25_index = BM25Okapi(tokenized_corpus)
        
        # Build Dense Index
        self.dense_model = SentenceTransformer(model_name)
        embeddings = self.dense_model.encode(all_chunks_text, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')
        
        # Normalize vectors for Cosine Similarity
        faiss.normalize_L2(embeddings)
        self.dimension = embeddings.shape[1]
        
        # Inner Product
        self.faiss_index = faiss.IndexFlatIP(self.dimension)
        self.faiss_index.add(embeddings)
        print("Dense Index Construction Done")

    def bm25(self, query, top_k=100):
        """
        Search documents using the BM25 model
        """
        tokenized_query = tokenize(query)
        scores = self.bm25_index.get_scores(tokenized_query)
        top_n_indices = np.argsort(scores)[::-1][:top_k]
        
        return {idx: scores[idx] for idx in top_n_indices}

    def dense(self, query, top_k=100):
        """
        Search documents using Dense model and FAISS (Cosine Similarity)
        """
        query_embedding = self.dense_model.encode([query]).astype('float32')
        faiss.normalize_L2(query_embedding) # Normalize query as well
        
        distances, indices = self.faiss_index.search(query_embedding, top_k)
        
        results = {}
        for i in range(len(indices[0])):
            if indices[0][i] != -1:
                results[indices[0][i]] = distances[0][i]
                
        return results

    def normalize_scores(self, score_dict):
        """
        Normalization to [0, 1].
        Since both BM25 and Cosine Similarity are 'higher is better', no inverse is needed.
        """
        if not score_dict:
            return {}

        scores = list(score_dict.values())
        max_s = max(scores)
        min_s = min(scores)

        if max_s == min_s:
            return {k: 1.0 for k in score_dict.keys()}
            
        return {k: (v - min_s) / (max_s - min_s) for k, v in score_dict.items()}

    def weighted_hybrid(self, query, alpha=0.7, top_k=100):
        """
        Combine BM25 and Dense scores using a weight (alpha)
        """
        bm25_scores = self.bm25(query, top_k=top_k)
        dense_scores = self.dense(query, top_k=top_k)
        
        norm_bm25 = self.normalize_scores(bm25_scores)
        norm_dense = self.normalize_scores(dense_scores)
        
        hybrid_scores = {}
        all_docs = set(norm_bm25.keys()).union(set(norm_dense.keys()))
        
        for doc_id in all_docs:
            bm25_s = norm_bm25.get(doc_id, 0.0)
            dense_s = norm_dense.get(doc_id, 0.0)
            hybrid_scores[doc_id] = (1 - alpha) * bm25_s + alpha * dense_s
            
        sorted_results = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return {doc_id: score for doc_id, score in sorted_results}

    def rrf(self, query, k_param=60, top_k=100):
        """
        Combine results using Reciprocal Rank Fusion (RRF)
        """
        bm25_scores = self.bm25(query, top_k=top_k)
        dense_scores = self.dense(query, top_k=top_k)
        
        rrf_scores = {}
        
        # BM25 Ranking
        bm25_ranked = sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
        for rank, (doc_id, _) in enumerate(bm25_ranked):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_param + rank + 1)
            
        # Dense Ranking
        dense_ranked = sorted(dense_scores.items(), key=lambda x: x[1], reverse=True)
        for rank, (doc_id, _) in enumerate(dense_ranked):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_param + rank + 1)
            
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return {doc_id: score for doc_id, score in sorted_results}

if __name__ == "__main__":
    dummy_chunks = ["finance text 1", "finance text 2"]
    dummy_meta = [{"id": 1}, {"id": 2}]
    retriever = FinanceRetriever(dummy_chunks, dummy_meta)
    rrf_results = retriever.rrf("revenue growth")