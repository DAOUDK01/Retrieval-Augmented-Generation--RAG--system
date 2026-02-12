"""
Example usage of the RAG system.

This script demonstrates how to use the RAG system to ingest PDF documents
and query them for answers.
"""

import os
import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src import RAGPipeline

def main():
    """Main example function."""
    print("🚀 RAG System Example")
    print("=" * 50)
    
    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Please set your OPENAI_API_KEY environment variable")
        print("   You can create a .env file with:")
        print("   OPENAI_API_KEY=your_api_key_here")
        return
    
    try:
        # Initialize RAG pipeline
        print("📚 Initializing RAG pipeline...")
        rag = RAGPipeline(vector_store_path="./data/vector_store")
        print("✅ Pipeline initialized successfully!")
        
        # Example PDF ingestion (you'll need to provide your own PDF)
        pdf_path = "example.pdf"  # Replace with your PDF path
        
        if not os.path.exists(pdf_path):
            print(f"📄 PDF file not found: {pdf_path}")
            print("   Please place a PDF file in the current directory and update the path")
            print("   or uncomment the ingestion code below after adding your PDF")
        else:
            print(f"📄 Ingesting PDF: {pdf_path}")
            result = rag.ingest(pdf_path)
            print(f"✅ Ingestion complete! Created {result['chunks_created']} chunks")
        
        # If you want to test without a PDF, you can comment out the ingestion
        # and proceed with querying if you have already ingested documents before
        
        # Example queries
        example_queries = [
            "What is this document about?",
            "Can you summarize the main points?",
            "What are the key conclusions?"
        ]
        
        print("\n🤔 Example Queries:")
        for i, query in enumerate(example_queries, 1):
            print(f"\n{i}. Query: {query}")
            
            # Uncomment the following lines to test querying:
            # try:
            #     answer = rag.query(query)
            #     print(f"   Answer: {answer['answer']}")
            #     print(f"   Confidence: {answer['confidence']:.2f}")
            #     print(f"   Sources: {len(answer['sources'])} chunks")
            # except Exception as e:
            #     print(f"   Error: {str(e)}")
        
        # System stats
        print("\n📊 System Statistics:")
        stats = rag.get_system_stats()
        print(f"   Documents indexed: {stats['indexed_documents_count']}")
        if stats.get('vector_store_stats'):
            print(f"   Total vectors: {stats['vector_store_stats']['total_vectors']}")
            print(f"   Embedding dimension: {stats['vector_store_stats']['embedding_dim']}")
        
        print("\n🎉 Example completed! Uncomment the query code to test with your own PDF.")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Make sure you have installed all requirements: pip install -r requirements.txt")
        print("2. Set your OPENAI_API_KEY environment variable")
        print("3. Ensure you have a valid PDF file to ingest")

if __name__ == "__main__":
    main()