"""
Configuration module for the RAG system.

This module provides centralized configuration management for the RAG system,
including default parameters, model configurations, and environment variables.
"""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv
import logging

# Load environment variables from .env file
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Configuration class for the RAG system."""
    
    # Text chunking parameters
    chunk_size: int = 1000
    overlap: int = 200
    
    # Retrieval parameters
    top_k: int = 10
    
    # Model configurations
    embedding_model: str = "all-MiniLM-L6-v2"
    openai_model: str = "gpt-3.5-turbo"
    
    # OpenAI API configuration
    openai_api_key: Optional[str] = None
    
    # File paths
    vector_store_path: str = "data/vector_store"
    
    # Generation parameters
    max_tokens: int = 500
    temperature: float = 0.1
    
    def __post_init__(self):
        """Post-initialization to load environment variables and validate config."""
        # Load OpenAI API key from environment
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        if not self.openai_api_key:
            logger.warning("OPENAI_API_KEY not found in environment variables. Please set it in .env file.")
        
        # Override defaults with environment variables if provided
        self.openai_model = os.getenv("OPENAI_MODEL", self.openai_model)
        self.embedding_model = os.getenv("EMBEDDING_MODEL", self.embedding_model)
        
        # Validate configuration
        self._validate_config()
    
    def _validate_config(self):
        """Validate configuration parameters."""
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        
        if self.overlap < 0:
            raise ValueError("overlap must be non-negative")
        
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be less than chunk_size")
        
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        
        if self.temperature < 0 or self.temperature > 2:
            logger.warning("temperature should be between 0 and 2 for optimal results")


# Global configuration instance
config = Config()