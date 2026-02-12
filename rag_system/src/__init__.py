"""
RAG System - A modular Retrieval-Augmented Generation system for PDF documents.

This package provides a complete RAG system with PDF ingestion, text chunking,
embedding generation, vector storage, and LLM-based answer generation.
"""

from .config import config
from .pipeline import RAGPipeline
from .ingestion import extract_text_from_pdf
from .chunking import chunk_text, chunk_text_with_metadata, smart_chunk_text
from .embeddings import EmbeddingModel
from .vector_store import VectorStore
from .retriever import Retriever
from .generator import Generator

__version__ = "1.0.0"
__author__ = "RAG System"

__all__ = [
    'config',
    'RAGPipeline',
    'extract_text_from_pdf',
    'chunk_text',
    'chunk_text_with_metadata',
    'smart_chunk_text',
    'EmbeddingModel',
    'VectorStore',
    'Retriever',
    'Generator'
]