"""
Main RAG pipeline that orchestrates all components.

This module provides the main RAGPipeline class that coordinates PDF ingestion,
text processing, embedding generation, vector storage, and answer generation.
"""

import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import os
from datetime import datetime

from .config import config
from .ingestion import extract_text_from_pdf
from .chunking import chunk_text_with_metadata, smart_chunk_text
from .embeddings import EmbeddingModel
from .vector_store import VectorStore
from .retriever import Retriever
from .generator import Generator

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Complete RAG pipeline for PDF ingestion and question answering.
    """
    
    def __init__(self, vector_store_path: str = None, 
                 embedding_model_name: str = None,
                 openai_api_key: str = None):
        """
        Initialize the RAG pipeline.
        
        Args:
            vector_store_path (str): Path to save/load vector store
            embedding_model_name (str): Name of embedding model to use
            openai_api_key (str): OpenAI API key
        """
        self.vector_store_path = vector_store_path or config.vector_store_path
        self.embedding_model_name = embedding_model_name or config.embedding_model
        
        # Initialize components
        self.embedding_model = None
        self.vector_store = None
        self.retriever = None
        self.generator = None
        
        # Tracking
        self.indexed_documents = []
        self.is_initialized = False
        
        logger.info("Initializing RAG pipeline...")
        self._initialize_components(openai_api_key)
    
    def _initialize_components(self, openai_api_key: str = None):
        """Initialize all RAG components."""
        try:
            # Initialize embedding model
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self.embedding_model = EmbeddingModel(self.embedding_model_name)
            
            # Initialize vector store
            embedding_dim = self.embedding_model.get_embedding_dimension()
            self.vector_store = VectorStore(embedding_dim)
            
            # Try to load existing index
            if os.path.exists(self.vector_store_path):
                try:
                    logger.info(f"Loading existing vector store from {self.vector_store_path}")
                    self.vector_store.load_index(self.vector_store_path)
                    logger.info(f"Loaded existing index with {self.vector_store.index.ntotal} vectors")
                except Exception as e:
                    logger.warning(f"Failed to load existing index: {str(e)}. Will create new index.")
            
            # Initialize retriever
            self.retriever = Retriever(self.embedding_model, self.vector_store)
            
            # Initialize generator
            self.generator = Generator(api_key=openai_api_key)
            
            self.is_initialized = True
            logger.info("RAG pipeline successfully initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {str(e)}")
            raise RuntimeError(f"Pipeline initialization failed: {str(e)}")
    
    def ingest(self, pdf_path: str, chunk_size: int = None, overlap: int = None, 
              metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Ingest a PDF document into the RAG system.
        
        Args:
            pdf_path (str): Path to the PDF file
            chunk_size (int): Size of text chunks (uses config default if None)
            overlap (int): Overlap between chunks (uses config default if None)
            metadata (Dict[str, Any]): Additional metadata for the document
            
        Returns:
            Dict[str, Any]: Ingestion results including statistics
            
        Raises:
            RuntimeError: If ingestion fails
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        pdf_path = str(Path(pdf_path).resolve())
        chunk_size = chunk_size or config.chunk_size
        overlap = overlap or config.overlap
        
        logger.info(f"Starting ingestion of PDF: {pdf_path}")
        
        try:
            # Extract text from PDF
            logger.info("Extracting text from PDF...")
            text_content = extract_text_from_pdf(pdf_path)
            
            if not text_content.strip():
                raise ValueError("No text content extracted from PDF")
            
            # Prepare document metadata
            doc_metadata = {
                'source': pdf_path,
                'source_type': 'pdf',
                'filename': Path(pdf_path).name,
                'ingestion_date': datetime.now().isoformat(),
                'text_length': len(text_content),
                'chunk_size': chunk_size,
                'overlap': overlap
            }
            
            if metadata:
                doc_metadata.update(metadata)
            
            # Chunk the text
            logger.info(f"Chunking text with size={chunk_size}, overlap={overlap}")
            chunks_with_metadata = chunk_text_with_metadata(
                text_content, chunk_size, overlap, doc_metadata
            )
            
            if not chunks_with_metadata:
                raise ValueError("No chunks created from text content")
            
            logger.info(f"Created {len(chunks_with_metadata)} chunks")
            
            # Generate embeddings
            logger.info("Generating embeddings for chunks...")
            chunk_texts = [chunk['text'] for chunk in chunks_with_metadata]
            embeddings = self.embedding_model.embed_documents(chunk_texts)
            
            # Add to vector store
            if self.vector_store.index is None:
                logger.info("Building new vector index...")
                self.vector_store.build_index(embeddings, chunks_with_metadata)
            else:
                logger.info("Adding vectors to existing index...")
                self.vector_store.add_vectors(embeddings, chunks_with_metadata)
            
            # Save vector store
            logger.info(f"Saving vector store to {self.vector_store_path}")
            self.vector_store.save_index(self.vector_store_path)
            
            # Update tracking
            self.indexed_documents.append({
                'path': pdf_path,
                'filename': Path(pdf_path).name,
                'chunks': len(chunks_with_metadata),
                'ingestion_date': doc_metadata['ingestion_date'],
                'metadata': doc_metadata
            })
            
            # Prepare results
            results = {
                'success': True,
                'document_path': pdf_path,
                'text_length': len(text_content),
                'chunks_created': len(chunks_with_metadata),
                'embeddings_generated': embeddings.shape[0],
                'total_vectors_in_store': self.vector_store.index.ntotal,
                'ingestion_date': doc_metadata['ingestion_date']
            }
            
            logger.info(f"Successfully ingested PDF: {results}")
            return results
            
        except Exception as e:
            logger.error(f"Failed to ingest PDF {pdf_path}: {str(e)}")
            raise RuntimeError(f"PDF ingestion failed: {str(e)}")
    
    def query(self, question: str, k: int = None, 
             include_sources: bool = True) -> Dict[str, Any]:
        """
        Query the RAG system for an answer.
        
        Args:
            question (str): Question to ask
            k (int): Number of relevant chunks to retrieve (uses config default if None)
            include_sources (bool): Whether to include source information
            
        Returns:
            Dict[str, Any]: Answer with sources and metadata
            
        Raises:
            RuntimeError: If query processing fails
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        if self.vector_store.index is None or self.vector_store.index.ntotal == 0:
            return {
                'answer': "I don't know. No documents have been indexed yet. Please ingest some documents first.",
                'sources': [],
                'confidence': 0.0,
                'has_answer': False,
                'query_time': datetime.now().isoformat()
            }
        
        k = k or config.top_k
        
        logger.info(f"Processing query: '{question[:100]}...'")
        
        try:
            start_time = datetime.now()
            
            # Retrieve relevant documents
            logger.info(f"Retrieving top {k} relevant documents...")
            retrieved_docs = self.retriever.retrieve(question, k=k)
            
            if not retrieved_docs:
                logger.warning("No relevant documents found")
                return {
                    'answer': "I don't know. No relevant information was found to answer your question.",
                    'sources': [],
                    'confidence': 0.0,
                    'has_answer': False,
                    'query_time': datetime.now().isoformat(),
                    'retrieval_time_ms': (datetime.now() - start_time).total_seconds() * 1000
                }
            
            # Generate answer with sources
            logger.info("Generating answer...")
            result = self.generator.generate_answer_with_sources(question, retrieved_docs)
            
            # Add timing and additional metadata
            end_time = datetime.now()
            result.update({
                'query': question,
                'query_time': end_time.isoformat(),
                'retrieval_time_ms': (end_time - start_time).total_seconds() * 1000,
                'retrieved_chunks': len(retrieved_docs),
                'k_used': k
            })
            
            # Include detailed sources if requested
            if include_sources and result['sources']:
                for source in result['sources']:
                    source['original_metadata'] = source.get('metadata', {})
            
            logger.info(f"Query completed. Answer generated: {result['has_answer']}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to process query '{question}': {str(e)}")
            raise RuntimeError(f"Query processing failed: {str(e)}")
    
    def batch_ingest(self, pdf_paths: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Ingest multiple PDF documents.
        
        Args:
            pdf_paths (List[str]): List of PDF file paths
            **kwargs: Additional arguments passed to ingest()
            
        Returns:
            List[Dict[str, Any]]: Results for each document
        """
        results = []
        
        logger.info(f"Starting batch ingestion of {len(pdf_paths)} documents")
        
        for i, pdf_path in enumerate(pdf_paths):
            logger.info(f"Processing document {i+1}/{len(pdf_paths)}: {pdf_path}")
            
            try:
                result = self.ingest(pdf_path, **kwargs)
                result['batch_index'] = i
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to ingest {pdf_path}: {str(e)}")
                results.append({
                    'success': False,
                    'document_path': pdf_path,
                    'error': str(e),
                    'batch_index': i
                })
        
        successful = sum(1 for r in results if r.get('success', False))
        logger.info(f"Batch ingestion completed: {successful}/{len(pdf_paths)} successful")
        
        return results
    
    def get_system_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive system statistics.
        
        Returns:
            Dict[str, Any]: System statistics and status
        """
        stats = {
            'is_initialized': self.is_initialized,
            'indexed_documents_count': len(self.indexed_documents),
            'indexed_documents': self.indexed_documents,
            'vector_store_path': self.vector_store_path,
            'embedding_model_name': self.embedding_model_name
        }
        
        if self.is_initialized:
            stats.update({
                'vector_store_stats': self.vector_store.get_stats(),
                'retrieval_stats': self.retriever.get_retrieval_stats() if self.retriever else None,
                'generator_model': self.generator.model_name if self.generator else None
            })
        
        return stats
    
    def reset_index(self):
        """Reset the vector index and clear all ingested documents."""
        logger.info("Resetting vector index...")
        
        if self.vector_store:
            embedding_dim = self.embedding_model.get_embedding_dimension()
            self.vector_store = VectorStore(embedding_dim)
        
        self.indexed_documents = []
        
        # Remove saved index files
        if os.path.exists(self.vector_store_path):
            import shutil
            shutil.rmtree(self.vector_store_path)
            logger.info("Removed existing vector store files")
        
        logger.info("Vector index reset completed")
    
    def search_documents(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """
        Search for documents without generating an answer.
        
        Args:
            query (str): Search query
            k (int): Number of results to return
            
        Returns:
            List[Dict[str, Any]]: Search results with metadata
        """
        if not self.is_initialized or self.vector_store.index is None:
            return []
        
        try:
            return self.retriever.retrieve(query, k=k)
        except Exception as e:
            logger.error(f"Document search failed: {str(e)}")
            return []