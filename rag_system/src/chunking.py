"""
Text chunking module for splitting documents into overlapping chunks.

This module provides functionality to split text into manageable chunks
with configurable size and overlap for optimal retrieval performance.
"""

import logging
from typing import List, Dict, Any
import re

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Split text into overlapping chunks of specified size.
    
    Args:
        text (str): Input text to be chunked
        chunk_size (int): Maximum size of each chunk in characters
        overlap (int): Number of characters to overlap between chunks
        
    Returns:
        List[str]: List of text chunks with overlap
        
    Raises:
        ValueError: If chunk_size <= 0 or overlap < 0 or overlap >= chunk_size
    """
    # Validate input parameters
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    
    # Handle empty or very short text
    if not text or not text.strip():
        logger.warning("Empty text provided for chunking")
        return []
    
    text = text.strip()
    
    if len(text) <= chunk_size:
        logger.info(f"Text length ({len(text)}) is smaller than chunk size ({chunk_size}), returning single chunk")
        return [text]
    
    logger.info(f"Chunking text of length {len(text)} with chunk_size={chunk_size}, overlap={overlap}")
    
    chunks = []
    start = 0
    
    while start < len(text):
        # Calculate end position for current chunk
        end = start + chunk_size
        
        # If this is the last chunk, include all remaining text
        if end >= len(text):
            chunk = text[start:]
        else:
            chunk = text[start:end]
            
            # Try to break at sentence boundaries to maintain coherence
            chunk = _break_at_sentence_boundary(chunk, text, start, end)
        
        # Only add non-empty chunks
        if chunk.strip():
            chunks.append(chunk.strip())
        
        # If we've reached the end, break
        if end >= len(text):
            break
            
        # Calculate next start position with overlap
        start = end - overlap
    
    logger.info(f"Created {len(chunks)} chunks from text")
    return chunks


def chunk_text_with_metadata(text: str, chunk_size: int = 1000, overlap: int = 200, 
                           source_metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks with metadata.
    
    Args:
        text (str): Input text to be chunked
        chunk_size (int): Maximum size of each chunk in characters
        overlap (int): Number of characters to overlap between chunks
        source_metadata (Dict[str, Any]): Metadata to include with each chunk
        
    Returns:
        List[Dict[str, Any]]: List of dictionaries containing chunk text and metadata
    """
    chunks = chunk_text(text, chunk_size, overlap)
    
    if source_metadata is None:
        source_metadata = {}
    
    chunks_with_metadata = []
    
    for i, chunk in enumerate(chunks):
        chunk_metadata = {
            'text': chunk,
            'chunk_id': i,
            'chunk_size': len(chunk),
            'total_chunks': len(chunks),
            **source_metadata
        }
        chunks_with_metadata.append(chunk_metadata)
    
    return chunks_with_metadata


def _break_at_sentence_boundary(chunk: str, full_text: str, start: int, end: int) -> str:
    """
    Try to break chunk at sentence boundary for better coherence.
    
    Args:
        chunk (str): Current chunk text
        full_text (str): Full source text
        start (int): Start position in full text
        end (int): End position in full text
        
    Returns:
        str: Chunk broken at sentence boundary if possible, otherwise original chunk
    """
    # Sentence ending patterns
    sentence_endings = r'[.!?]\s+'
    
    # Look for sentence endings in the last 20% of the chunk
    search_start = int(len(chunk) * 0.8)
    search_region = chunk[search_start:]
    
    # Find all sentence endings in the search region
    sentence_matches = list(re.finditer(sentence_endings, search_region))
    
    if sentence_matches:
        # Take the last sentence ending
        last_match = sentence_matches[-1]
        break_point = search_start + last_match.end()
        
        # Make sure we don't break in the middle of a sentence
        if break_point < len(chunk):
            return chunk[:break_point].strip()
    
    # If no good break point found, try paragraph breaks
    paragraph_break = chunk.rfind('\n\n')
    if paragraph_break > len(chunk) * 0.5:  # Only if in the latter half
        return chunk[:paragraph_break].strip()
    
    # Fall back to original chunk
    return chunk


def smart_chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Intelligent text chunking that preserves document structure.
    
    This function attempts to chunk text while preserving paragraphs, 
    sentences, and other structural elements when possible.
    
    Args:
        text (str): Input text to be chunked
        chunk_size (int): Target size of each chunk in characters
        overlap (int): Number of characters to overlap between chunks
        
    Returns:
        List[str]: List of intelligently chunked text segments
    """
    # First, try to split by paragraphs
    paragraphs = text.split('\n\n')
    
    if len(paragraphs) == 1:
        # No paragraph breaks, fall back to regular chunking
        return chunk_text(text, chunk_size, overlap)
    
    chunks = []
    current_chunk = ""
    
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        
        # If adding this paragraph would exceed chunk size
        if len(current_chunk) + len(paragraph) + 2 > chunk_size:
            # Save current chunk if it's not empty
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            
            # If paragraph itself is larger than chunk_size, split it
            if len(paragraph) > chunk_size:
                para_chunks = chunk_text(paragraph, chunk_size, overlap)
                chunks.extend(para_chunks[:-1])  # Add all but the last chunk
                current_chunk = para_chunks[-1] if para_chunks else ""
            else:
                current_chunk = paragraph
        else:
            # Add paragraph to current chunk
            if current_chunk:
                current_chunk += "\n\n" + paragraph
            else:
                current_chunk = paragraph
    
    # Add the final chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    # Apply overlap if we have multiple chunks
    if len(chunks) > 1 and overlap > 0:
        overlapped_chunks = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped_chunks.append(chunk)
            else:
                # Add overlap from previous chunk
                prev_chunk = chunks[i-1]
                if len(prev_chunk) > overlap:
                    overlap_text = prev_chunk[-overlap:] + "\n\n" + chunk
                else:
                    overlap_text = prev_chunk + "\n\n" + chunk
                overlapped_chunks.append(overlap_text)
        return overlapped_chunks
    
    return chunks