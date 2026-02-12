"""
Simple test to verify core functionality without model downloads.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def quick_test():
    """Test basic functionality without embedding models."""
    print("🚀 Quick RAG System Test")
    print("=" * 30)
    
    # Test 1: Configuration
    print("✅ Testing configuration...")
    from src.config import config
    print(f"   Chunk size: {config.chunk_size}")
    print(f"   Overlap: {config.overlap}")
    print(f"   Top-k: {config.top_k}")
    
    # Test 2: Text chunking
    print("\n✅ Testing text chunking...")
    from src.chunking import chunk_text, chunk_text_with_metadata
    
    sample_text = "This is a sample document for testing. " * 50
    chunks = chunk_text(sample_text, chunk_size=200, overlap=50)
    
    print(f"   Created {len(chunks)} chunks from {len(sample_text)} characters")
    print(f"   First chunk preview: {chunks[0][:60]}...")
    
    # Test 3: Metadata functionality  
    chunks_with_meta = chunk_text_with_metadata(
        sample_text, 
        chunk_size=200, 
        overlap=50,
        source_metadata={'source': 'test.pdf', 'type': 'sample'}
    )
    
    print(f"   Chunks with metadata: {len(chunks_with_meta)}")
    print(f"   Sample metadata: {list(chunks_with_meta[0].keys())}")
    
    # Test 4: PDF ingestion (without actual file)
    print("\n✅ Testing PDF ingestion module...")
    from src.ingestion import extract_text_from_pdf, validate_pdf
    print(f"   PDF extraction function available: {callable(extract_text_from_pdf)}")
    
    # Test 5: Vector store setup
    print("\n✅ Testing vector store...")
    from src.vector_store import VectorStore
    
    vector_store = VectorStore(embedding_dim=384)  # Standard sentence-transformer size
    print(f"   Vector store initialized with dim: {vector_store.embedding_dim}")
    
    print("\n🎉 Core functionality test completed!")
    print("\n📋 Summary:")
    print("   • Configuration ✅")
    print("   • Text chunking ✅") 
    print("   • Metadata handling ✅")
    print("   • PDF ingestion module ✅")
    print("   • Vector store ✅")
    
    print("\n🔄 Next steps:")
    print("   1. Let sentence-transformers model download complete")
    print("   2. Set OPENAI_API_KEY in .env file") 
    print("   3. Run full test with: python test_rag.py")
    
    return True

if __name__ == "__main__":
    try:
        quick_test()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()