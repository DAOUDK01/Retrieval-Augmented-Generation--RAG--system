"""
PDF ingestion module for extracting text from PDF documents.

This module provides functionality to extract text content from PDF files
using pypdf library with comprehensive error handling and logging.
"""

import logging
from pathlib import Path
from typing import Optional

from pypdf import PdfReader

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text content from a PDF file.
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        str: Extracted text content from the PDF
        
    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        ValueError: If the file is not a valid PDF or is corrupted
        PermissionError: If the PDF is password protected or access denied
    """
    pdf_file = Path(pdf_path)
    
    # Validate file existence
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    # Validate file extension
    if pdf_file.suffix.lower() != '.pdf':
        raise ValueError(f"File must be a PDF: {pdf_path}")
    
    logger.info(f"Starting text extraction from: {pdf_path}")
    
    try:
        # Initialize PDF reader
        reader = PdfReader(pdf_path)
        
        # Check if PDF is encrypted
        if reader.is_encrypted:
            logger.error(f"PDF is password protected: {pdf_path}")
            raise PermissionError(f"Cannot read encrypted PDF: {pdf_path}")
        
        # Extract text from all pages
        text_content = []
        total_pages = len(reader.pages)
        
        logger.info(f"Extracting text from {total_pages} pages")
        
        for page_num, page in enumerate(reader.pages, 1):
            try:
                page_text = page.extract_text()
                if page_text.strip():  # Only add non-empty pages
                    text_content.append(page_text)
                    logger.debug(f"Extracted text from page {page_num}/{total_pages}")
                else:
                    logger.warning(f"Page {page_num} appears to be empty or contains no extractable text")
            except Exception as e:
                logger.warning(f"Failed to extract text from page {page_num}: {str(e)}")
                continue
        
        if not text_content:
            logger.warning(f"No text content extracted from PDF: {pdf_path}")
            return ""
        
        # Join all page content
        full_text = "\n\n".join(text_content)
        
        logger.info(f"Successfully extracted {len(full_text)} characters from {len(text_content)} pages")
        return full_text
        
    except Exception as e:
        if "password" in str(e).lower() or "encrypted" in str(e).lower():
            raise PermissionError(f"PDF is password protected: {pdf_path}")
        elif "corrupt" in str(e).lower() or "invalid" in str(e).lower():
            raise ValueError(f"PDF file appears to be corrupted: {pdf_path}")
        else:
            logger.error(f"Unexpected error reading PDF {pdf_path}: {str(e)}")
            raise ValueError(f"Failed to read PDF file: {str(e)}")


def validate_pdf(pdf_path: str) -> bool:
    """
    Validate if a PDF file can be read and processed.
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        bool: True if PDF is valid and readable, False otherwise
    """
    try:
        extract_text_from_pdf(pdf_path)
        return True
    except Exception as e:
        logger.warning(f"PDF validation failed for {pdf_path}: {str(e)}")
        return False