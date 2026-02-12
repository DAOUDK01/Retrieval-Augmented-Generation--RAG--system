"""
Retrieval module for coordinating query embedding and vector search.

This module provides functionality to retrieve relevant document chunks
based on query similarity using embedding models and vector stores.
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

from .embeddings import EmbeddingModel
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieval system that combines embedding generation and vector search.
    """
    
    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore):
        """
        Initialize the retriever.
        
        Args:
            embedding_model (EmbeddingModel): Model for generating query embeddings
            vector_store (VectorStore): Vector store for similarity search
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        
        # Validate compatibility
        if vector_store.embedding_dim != embedding_model.get_embedding_dimension():
            raise ValueError(
                f"Embedding dimension mismatch: "
                f"model={embedding_model.get_embedding_dimension()}, "
                f"store={vector_store.embedding_dim}"
            )
        
        logger.info("Initialized retriever with embedding model and vector store")
    
    def retrieve(self, query: str, k: int = 5, 
                min_score: float = 0.0) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most relevant documents for a query.
        
        Args:
            query (str): Search query
            k (int): Number of top results to return
            min_score (float): Minimum similarity score threshold
            
        Returns:
            List[Dict[str, Any]]: Retrieved documents with metadata and scores
            
        Raises:
            ValueError: If query is empty or k is invalid
            RuntimeError: If retrieval fails
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        if k <= 0:
            raise ValueError("k must be positive")
        
        try:
            logger.info(f"Retrieving top-{k} documents for query: '{query[:50]}...'")
            
            # Generate query embedding
            query_embedding = self.embedding_model.embed_query(query)
            
            # Search vector store
            search_results = self.vector_store.search(query_embedding, k)
            
            # Filter by minimum score and format results
            filtered_results = []
            for result in search_results:
                if result['score'] >= min_score:
                    # Enhance result with additional information
                    enhanced_result = {
                        'text': result['metadata'].get('text', ''),
                        'score': result['score'],
                        'chunk_id': result['metadata'].get('chunk_id', result['index']),
                        'source': result['metadata'].get('source', 'unknown'),
                        'metadata': result['metadata'],
                        'rank': result['rank']
                    }
                    filtered_results.append(enhanced_result)
            
            logger.info(f"Retrieved {len(filtered_results)} documents (filtered from {len(search_results)})")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Retrieval failed for query '{query}': {str(e)}")
            raise RuntimeError(f"Document retrieval failed: {str(e)}")
    
    def retrieve_with_reranking(self, query: str, k: int = 10, 
                               final_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve documents with two-stage retrieval and reranking.
        
        First retrieves more candidates than needed, then reranks using
        more sophisticated similarity computation.
        
        Args:
            query (str): Search query
            k (int): Number of initial candidates to retrieve
            final_k (int): Number of final results after reranking
            
        Returns:
            List[Dict[str, Any]]: Reranked retrieved documents
        """
        if final_k > k:
            logger.warning(f"final_k ({final_k}) is greater than k ({k}), setting k = final_k")
            k = final_k
        
        # First stage: retrieve more candidates
        candidates = self.retrieve(query, k=k)
        
        if len(candidates) <= final_k:
            return candidates
        
        # Second stage: rerank using more detailed similarity
        try:
            query_embedding = self.embedding_model.embed_query(query)
            
            # Extract embeddings for candidates (if available in metadata)
            candidate_texts = [c['text'] for c in candidates]
            candidate_embeddings = self.embedding_model.embed_documents(candidate_texts, show_progress=False)
            
            # Compute detailed similarities
            similarities = self.embedding_model.compute_similarity(query_embedding, candidate_embeddings)
            
            # Update scores and rerank
            for i, candidate in enumerate(candidates):
                candidate['rerank_score'] = float(similarities[i])
            
            # Sort by reranking score and take top final_k
            reranked = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)[:final_k]
            
            # Update ranks
            for i, result in enumerate(reranked):
                result['rank'] = i + 1
                result['original_rank'] = candidates.index(result) + 1
            
            logger.info(f"Reranked {len(candidates)} candidates to top {final_k}")
            return reranked
            
        except Exception as e:
            logger.warning(f"Reranking failed, returning original results: {str(e)}")
            return candidates[:final_k]
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the retrieval system.
        
        Returns:
            Dict[str, Any]: Statistics including index size and model info
        """
        return {
            'vector_store_stats': self.vector_store.get_stats(),
            'embedding_model': self.embedding_model.model_name,
            'embedding_dimension': self.embedding_model.get_embedding_dimension(),
            'device': self.embedding_model.device
        }
    
    def search_by_similarity_threshold(self, query: str, 
                                     similarity_threshold: float = 0.7,
                                     max_results: int = 20) -> List[Dict[str, Any]]:
        """
        Retrieve all documents above a similarity threshold.
        
        Args:
            query (str): Search query
            similarity_threshold (float): Minimum similarity score (0-1)
            max_results (int): Maximum number of results to return
            
        Returns:
            List[Dict[str, Any]]: All documents above the threshold
        """
        # Retrieve more results than needed to find all above threshold
        candidates = self.retrieve(query, k=min(max_results, self.vector_store.index.ntotal))
        
        # Filter by threshold
        filtered = [doc for doc in candidates if doc['score'] >= similarity_threshold]
        
        logger.info(f"Found {len(filtered)} documents above similarity threshold {similarity_threshold}")
        return filtered[:max_results]
    
    def multi_query_retrieve(self, queries: List[str], k: int = 5,
                           merge_strategy: str = "unique") -> List[Dict[str, Any]]:
        """
        Retrieve documents for multiple queries and merge results.
        
        Args:
            queries (List[str]): List of search queries
            k (int): Number of results per query
            merge_strategy (str): How to merge results ("unique", "union", "intersection")
            
        Returns:
            List[Dict[str, Any]]: Merged retrieval results
        """
        all_results = []
        
        for i, query in enumerate(queries):
            try:
                results = self.retrieve(query, k=k)
                # Add query info to metadata
                for result in results:
                    result['query_id'] = i
                    result['query'] = query
                all_results.extend(results)
            except Exception as e:
                logger.warning(f"Failed to retrieve for query '{query}': {str(e)}")
        
        # Merge results based on strategy
        if merge_strategy == "unique":
            # Remove duplicates based on chunk_id
            seen_chunks = set()
            unique_results = []
            for result in all_results:
                chunk_id = result.get('chunk_id', result.get('text', ''))
                if chunk_id not in seen_chunks:
                    seen_chunks.add(chunk_id)
                    unique_results.append(result)
            
            # Sort by best score
            merged_results = sorted(unique_results, key=lambda x: x['score'], reverse=True)
            
        elif merge_strategy == "union":
            # Keep all results, sort by score
            merged_results = sorted(all_results, key=lambda x: x['score'], reverse=True)
            
        else:
            raise ValueError(f"Unknown merge strategy: {merge_strategy}")
        
        # Update ranks
        for i, result in enumerate(merged_results):
            result['final_rank'] = i + 1
        
        logger.info(f"Merged {len(all_results)} results into {len(merged_results)} using {merge_strategy} strategy")
        return merged_results