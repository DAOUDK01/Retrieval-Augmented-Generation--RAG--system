"""
Embedding generation module using sentence-transformers.

This module provides functionality to generate embeddings for documents and queries
using pre-trained sentence transformer models with GPU acceleration when available.
"""

import logging
from typing import List, Union
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    Wrapper class for sentence-transformers model to generate embeddings.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = None):
        """
        Initialize the embedding model.
        
        Args:
            model_name (str): Name of the sentence-transformer model to use
            device (str): Device to run the model on ('cuda', 'cpu', or None for auto-detect)
        """
        self.model_name = model_name
        
        # Auto-detect device if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Initializing embedding model: {model_name} on device: {self.device}")
        
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
            logger.info(f"Successfully loaded model {model_name}")
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {str(e)}")
            raise RuntimeError(f"Could not initialize embedding model: {str(e)}")
        
        # Get embedding dimension
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model embedding dimension: {self.embedding_dim}")
    
    def embed_documents(self, texts: List[str], batch_size: int = 32, 
                       show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for a list of documents.
        
        Args:
            texts (List[str]): List of text documents to embed
            batch_size (int): Batch size for processing
            show_progress (bool): Whether to show progress bar
            
        Returns:
            np.ndarray: Array of embeddings with shape (n_documents, embedding_dim)
            
        Raises:
            ValueError: If texts list is empty
            RuntimeError: If embedding generation fails
        """
        if not texts:
            raise ValueError("Cannot generate embeddings for empty text list")
        
        # Filter out empty texts and keep track of indices
        non_empty_texts = []
        original_indices = []
        
        for i, text in enumerate(texts):
            if text and text.strip():
                non_empty_texts.append(text.strip())
                original_indices.append(i)
            else:
                logger.warning(f"Empty text found at index {i}, skipping")
        
        if not non_empty_texts:
            raise ValueError("All provided texts are empty")
        
        logger.info(f"Generating embeddings for {len(non_empty_texts)} documents")
        
        try:
            # Generate embeddings with optional progress bar
            if show_progress and len(non_empty_texts) > batch_size:
                embeddings = []
                for i in tqdm(range(0, len(non_empty_texts), batch_size), 
                            desc="Generating embeddings"):
                    batch = non_empty_texts[i:i + batch_size]
                    batch_embeddings = self.model.encode(
                        batch, 
                        convert_to_numpy=True,
                        show_progress_bar=False,
                        batch_size=batch_size
                    )
                    embeddings.append(batch_embeddings)
                embeddings = np.vstack(embeddings)
            else:
                embeddings = self.model.encode(
                    non_empty_texts,
                    convert_to_numpy=True,
                    show_progress_bar=show_progress,
                    batch_size=batch_size
                )
            
            # Create full embeddings array with zeros for empty texts
            full_embeddings = np.zeros((len(texts), self.embedding_dim))
            full_embeddings[original_indices] = embeddings
            
            logger.info(f"Successfully generated embeddings with shape: {full_embeddings.shape}")
            return full_embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {str(e)}")
            raise RuntimeError(f"Embedding generation failed: {str(e)}")
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query.
        
        Args:
            query (str): Query text to embed
            
        Returns:
            np.ndarray: Query embedding vector
            
        Raises:
            ValueError: If query is empty
            RuntimeError: If embedding generation fails
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            logger.debug(f"Generating embedding for query: {query[:50]}...")
            embedding = self.model.encode(
                query.strip(),
                convert_to_numpy=True,
                show_progress_bar=False
            )
            
            # Ensure we return a 2D array for consistency
            if embedding.ndim == 1:
                embedding = embedding.reshape(1, -1)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {str(e)}")
            raise RuntimeError(f"Query embedding generation failed: {str(e)}")
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.
        
        Returns:
            int: Embedding dimension
        """
        return self.embedding_dim
    
    def compute_similarity(self, query_embedding: np.ndarray, 
                          document_embeddings: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and document embeddings.
        
        Args:
            query_embedding (np.ndarray): Query embedding vector (1, embedding_dim)
            document_embeddings (np.ndarray): Document embeddings (n_docs, embedding_dim)
            
        Returns:
            np.ndarray: Similarity scores for each document
        """
        try:
            # Normalize embeddings
            query_norm = query_embedding / np.linalg.norm(query_embedding)
            doc_norms = document_embeddings / np.linalg.norm(document_embeddings, axis=1, keepdims=True)
            
            # Compute cosine similarity
            similarities = np.dot(doc_norms, query_norm.T).flatten()
            
            return similarities
            
        except Exception as e:
            logger.error(f"Failed to compute similarities: {str(e)}")
            raise RuntimeError(f"Similarity computation failed: {str(e)}")
    
    def __del__(self):
        """Cleanup method to free GPU memory if needed."""
        if hasattr(self, 'model') and self.device == 'cuda':
            try:
                # Clear CUDA cache if using GPU
                torch.cuda.empty_cache()
            except Exception:
                pass