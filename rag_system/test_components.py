"""
Simple test script to verify RAG components work individually.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test if we can import all modules."""
    print("🧪 Testing imports...")
    
    try:
        print("  ✅ Testing config...")
        from src.config import config
        print(f"     Chunk size: {config.chunk_size}")
        
        print("  ✅ Testing ingestion...")
        from src.ingestion import extract_text_from_pdf
        
        print("  ✅ Testing chunking...")
        from src.chunking import chunk_text
        
        print("  ✅ Testing embeddings...")
        from src.embeddings import EmbeddingModel
        
        print("  ✅ Testing vector store...")
        from src.vector_store import VectorStore
        
        print("  ✅ Testing retriever...")
        from src.retriever import Retriever
        
        print("  ✅ Testing generator...")
        from src.generator import Generator
        
        print("  ✅ Testing pipeline...")
        from src.pipeline import RAGPipeline
        
        print("🎉 All imports successful!")
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality without external dependencies."""
    print("\n🧪 Testing basic functionality...")
    
    try:
        # Test chunking
        from src.chunking import chunk_text
        test_text = "This is a test document. " * 100
        chunks = chunk_text(test_text, chunk_size=200, overlap=50)
        print(f"  ✅ Chunking: Created {len(chunks)} chunks from {len(test_text)} characters")
        
        # Test config
        from src.config import config
        print(f"  ✅ Config: chunk_size={config.chunk_size}, overlap={config.overlap}")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 RAG System Component Test")
    print("=" * 40)
    
    # Test imports
    if test_imports():
        # Test basic functionality
        test_basic_functionality()
        
        print("\n✨ Component test completed!")
        print("\nNext steps:")
        print("1. Set OPENAI_API_KEY in .env file")
        print("2. Add a PDF file to test with")
        print("3. Run: python example.py")
    else:
        print("\n❌ Component test failed. Please check dependencies.")