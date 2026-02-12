"""
Vector storage module using FAISS for efficient similarity search.

This module provides functionality to build, save, load, and search vector indices
using Facebook's FAISS library with support for metadata storage.
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import faiss

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Vector storage and retrieval system using FAISS.
    """
    
    def __init__(self, embedding_dim: int = 384):
        """
        Initialize the vector store.
        
        Args:
            embedding_dim (int): Dimension of the embeddings
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = []  # Store metadata for each vector
        self.is_trained = False
        
        logger.info(f"Initialized VectorStore with embedding dimension: {embedding_dim}")
    
    def build_index(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]] = None,
                   index_type: str = "flat") -> None:
        """
        Build FAISS index from embeddings.
        
        Args:
            embeddings (np.ndarray): Array of embeddings with shape (n_vectors, embedding_dim)
            metadata (List[Dict[str, Any]]): Optional metadata for each embedding
            index_type (str): Type of FAISS index ('flat', 'ivf_flat', 'hnsw')
            
        Raises:
            ValueError: If embeddings array is invalid
            RuntimeError: If index building fails
        """
        if embeddings is None or embeddings.size == 0:
            raise ValueError("Embeddings array cannot be empty")
        
        if len(embeddings.shape) != 2:
            raise ValueError("Embeddings must be a 2D array")
        
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch. Expected {self.embedding_dim}, got {embeddings.shape[1]}")
        
        n_vectors = embeddings.shape[0]
        logger.info(f"Building {index_type} index for {n_vectors} vectors")
        
        try:
            # Ensure embeddings are float32 (required by FAISS)
            embeddings = embeddings.astype(np.float32)
            
            # Create appropriate FAISS index
            if index_type == "flat":
                self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product for cosine similarity
            elif index_type == "ivf_flat":
                # Use IVF (Inverted File) for larger datasets
                nlist = min(100, max(1, n_vectors // 10))  # Number of clusters
                quantizer = faiss.IndexFlatIP(self.embedding_dim)
                self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist)
            elif index_type == "hnsw":
                # Hierarchical Navigable Small World graph
                self.index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
                self.index.hnsw.efConstruction = 40
                self.index.hnsw.efSearch = 16
            else:
                raise ValueError(f"Unsupported index type: {index_type}")
            
            # Train index if necessary
            if hasattr(self.index, 'is_trained') and not self.index.is_trained:
                logger.info("Training index...")
                self.index.train(embeddings)
            
            # Normalize embeddings for cosine similarity
            normalized_embeddings = self._normalize_embeddings(embeddings)
            
            # Add vectors to index
            self.index.add(normalized_embeddings)
            
            # Store metadata
            if metadata is None:
                self.metadata = [{"id": i} for i in range(n_vectors)]
            else:
                if len(metadata) != n_vectors:
                    raise ValueError(f"Metadata length ({len(metadata)}) must match embeddings count ({n_vectors})")
                self.metadata = metadata.copy()
            
            self.is_trained = True
            logger.info(f"Successfully built index with {self.index.ntotal} vectors")
            
        except Exception as e:
            logger.error(f"Failed to build index: {str(e)}")
            raise RuntimeError(f"Index building failed: {str(e)}")
    
    def add_vectors(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]] = None) -> None:
        """
        Add new vectors to an existing index.
        
        Args:
            embeddings (np.ndarray): New embeddings to add
            metadata (List[Dict[str, Any]]): Metadata for new embeddings
        """
        if self.index is None:
            raise RuntimeError("Index not initialized. Call build_index first.")
        
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch. Expected {self.embedding_dim}, got {embeddings.shape[1]}")
        
        n_new_vectors = embeddings.shape[0]
        
        # Normalize embeddings
        normalized_embeddings = self._normalize_embeddings(embeddings.astype(np.float32))
        
        # Add to index
        self.index.add(normalized_embeddings)
        
        # Add metadata
        if metadata is None:
            start_id = len(self.metadata)
            new_metadata = [{"id": start_id + i} for i in range(n_new_vectors)]
        else:
            if len(metadata) != n_new_vectors:
                raise ValueError(f"Metadata length must match embeddings count")
            new_metadata = metadata.copy()
        
        self.metadata.extend(new_metadata)
        
        logger.info(f"Added {n_new_vectors} vectors to index. Total: {self.index.ntotal}")
    
    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for top-k most similar vectors.
        
        Args:
            query_vector (np.ndarray): Query embedding vector
            k (int): Number of top results to return
            
        Returns:
            List[Dict[str, Any]]: List of search results with scores and metadata
            
        Raises:
            RuntimeError: If index is not built or search fails
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index first.")
        
        if not self.is_trained:
            raise RuntimeError("Index not trained")
        
        # Ensure query vector is the right shape and type
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        
        if query_vector.shape[1] != self.embedding_dim:
            raise ValueError(f"Query vector dimension mismatch. Expected {self.embedding_dim}, got {query_vector.shape[1]}")
        
        try:
            # Normalize query vector
            normalized_query = self._normalize_embeddings(query_vector.astype(np.float32))
            
            # Perform search
            k = min(k, self.index.ntotal)  # Don't search for more vectors than we have
            scores, indices = self.index.search(normalized_query, k)
            
            # Format results
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx >= 0:  # Valid index (FAISS returns -1 for invalid)
                    result = {
                        'score': float(score),
                        'index': int(idx),
                        'metadata': self.metadata[idx].copy() if idx < len(self.metadata) else {},
                        'rank': i + 1
                    }
                    results.append(result)
            
            logger.debug(f"Search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise RuntimeError(f"Vector search failed: {str(e)}")
    
    def save_index(self, path: str) -> None:
        """
        Save the index and metadata to disk.
        
        Args:
            path (str): Directory path to save the index
            
        Raises:
            RuntimeError: If index is not built or save fails
        """
        if self.index is None:
            raise RuntimeError("No index to save")
        
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        try:
            # Save FAISS index
            index_path = path / "faiss_index.bin"
            faiss.write_index(self.index, str(index_path))
            
            # Save metadata
            metadata_path = path / "metadata.pkl"
            with open(metadata_path, 'wb') as f:
                pickle.dump({
                    'metadata': self.metadata,
                    'embedding_dim': self.embedding_dim,
                    'is_trained': self.is_trained
                }, f)
            
            logger.info(f"Successfully saved index to {path}")
            
        except Exception as e:
            logger.error(f"Failed to save index: {str(e)}")
            raise RuntimeError(f"Index save failed: {str(e)}")
    
    def load_index(self, path: str) -> None:
        """
        Load index and metadata from disk.
        
        Args:
            path (str): Directory path containing the saved index
            
        Raises:
            FileNotFoundError: If index files don't exist
            RuntimeError: If loading fails
        """
        path = Path(path)
        index_path = path / "faiss_index.bin"
        metadata_path = path / "metadata.pkl"
        
        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(str(index_path))
            
            # Load metadata
            with open(metadata_path, 'rb') as f:
                data = pickle.load(f)
                self.metadata = data['metadata']
                self.embedding_dim = data['embedding_dim']
                self.is_trained = data['is_trained']
            
            logger.info(f"Successfully loaded index from {path} with {self.index.ntotal} vectors")
            
        except Exception as e:
            logger.error(f"Failed to load index: {str(e)}")
            raise RuntimeError(f"Index loading failed: {str(e)}")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dict[str, Any]: Dictionary containing store statistics
        """
        stats = {
            'total_vectors': self.index.ntotal if self.index else 0,
            'embedding_dim': self.embedding_dim,
            'is_trained': self.is_trained,
            'metadata_count': len(self.metadata)
        }
        
        if self.index:
            stats['index_type'] = type(self.index).__name__
        
        return stats
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Normalize embeddings to unit vectors for cosine similarity.
        
        Args:
            embeddings (np.ndarray): Input embeddings
            
        Returns:
            np.ndarray: Normalized embeddings
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.maximum(norms, 1e-8)
        return embeddings / norms