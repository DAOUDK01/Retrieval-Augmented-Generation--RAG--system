"""
Quick test script for RAG system with sample text.
Run this after setting OPENAI_API_KEY in .env
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_rag_pipeline():
    """Test RAG pipeline with sample text instead of PDF."""
    print("🚀 Testing RAG Pipeline")
    print("=" * 30)
    
    try:
        from src import RAGPipeline
        from src.chunking import chunk_text_with_metadata
        import tempfile
        import os
        
        # Initialize pipeline
        print("📚 Initializing RAG pipeline...")
        rag = RAGPipeline(vector_store_path="./test_vector_store")
        
        # Create sample text content
        sample_text = """
        The Retrieval-Augmented Generation (RAG) system is a powerful approach that combines 
        information retrieval with language generation. RAG works by first retrieving relevant 
        documents from a knowledge base, then using those documents as context to generate 
        more accurate and informative responses.
        
        Key components of a RAG system include:
        1. Document ingestion and preprocessing
        2. Text chunking with overlapping segments
        3. Vector embedding generation using transformer models
        4. Vector storage and similarity search using FAISS
        5. Context-aware response generation using large language models
        
        RAG systems are particularly useful for question-answering over large document collections,
        as they can provide fact-based responses grounded in the source material.
        """
        
        # Create chunks with metadata
        print("📄 Creating document chunks...")
        chunks_with_metadata = chunk_text_with_metadata(
            sample_text, 
            chunk_size=300, 
            overlap=50,
            source_metadata={'source': 'sample_document.pdf', 'type': 'test'}
        )
        
        # Generate embeddings and build index
        print("🔍 Generating embeddings...")
        chunk_texts = [chunk['text'] for chunk in chunks_with_metadata]
        embeddings = rag.embedding_model.embed_documents(chunk_texts)
        rag.vector_store.build_index(embeddings, chunks_with_metadata)
        
        print(f"✅ Index built with {len(chunks_with_metadata)} chunks")
        
        # Test queries
        test_queries = [
            "What is RAG?",
            "What are the key components of RAG?",
            "How does RAG work?"
        ]
        
        print("\n🤔 Testing queries:")
        for i, query in enumerate(test_queries, 1):
            print(f"\n{i}. Query: {query}")
            
            # Search for relevant chunks
            results = rag.retriever.retrieve(query, k=2)
            print(f"   Found {len(results)} relevant chunks")
            
            for j, result in enumerate(results):
                print(f"   - Chunk {j+1}: Score {result['score']:.3f}")
                print(f"     Text: {result['text'][:100]}...")
        
        print(f"\n🎉 RAG system test completed successfully!")
        print(f"   - {len(chunks_with_metadata)} chunks processed")
        print(f"   - {rag.vector_store.index.ntotal} vectors in index")
        print(f"   - All queries processed")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing RAG pipeline: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_rag_pipeline()