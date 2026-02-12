# RAG System - Retrieval-Augmented Generation for PDF Documents

A comprehensive, modular RAG (Retrieval-Augmented Generation) system built in Python that enables intelligent question-answering over PDF documents using vector search and large language models.

## 🚀 Features

- **PDF Ingestion**: Extract text from PDF documents with robust error handling
- **Smart Text Chunking**: Intelligent text segmentation with configurable overlap
- **Vector Embeddings**: Generate embeddings using sentence-transformers
- **FAISS Vector Search**: Efficient similarity search with multiple index types
- **OpenAI Integration**: Generate contextual answers using GPT models
- **Modular Architecture**: Clean separation of concerns for maintainability
- **Production Ready**: Comprehensive logging, error handling, and type hints

## 📁 Project Structure

```
rag_system/
├── src/
│   ├── __init__.py          # Package initialization
│   ├── config.py            # Configuration management
│   ├── ingestion.py         # PDF text extraction
│   ├── chunking.py          # Text chunking with overlap
│   ├── embeddings.py        # Sentence transformer embeddings
│   ├── vector_store.py      # FAISS vector storage
│   ├── retriever.py         # Document retrieval coordination
│   ├── generator.py         # LLM answer generation
│   └── pipeline.py          # Main RAG pipeline orchestration
├── requirements.txt         # Python dependencies
├── .env.example            # Environment variables template
├── example.py              # Usage example
└── README.md               # This file
```

## 🛠️ Installation

1. **Clone or download the project**:
   ```bash
   cd "c:\Users\daoud\OneDrive\Documents\Projects\Retrieval-Augmented Generation (RAG) system\rag_system"
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:
   ```bash
   copy .env.example .env
   ```
   Edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## 📚 Quick Start

### Basic Usage

```python
from src import RAGPipeline

# Initialize the RAG system
rag = RAGPipeline()

# Ingest a PDF document
result = rag.ingest("path/to/your/document.pdf")
print(f"Ingested {result['chunks_created']} chunks")

# Query the system
answer = rag.query("What is this document about?")
print(f"Answer: {answer['answer']}")
print(f"Confidence: {answer['confidence']}")
print(f"Sources: {len(answer['sources'])} relevant chunks")
```

### Advanced Usage

```python
import os
from src import RAGPipeline, config

# Configure custom settings
config.chunk_size = 800
config.overlap = 150
config.top_k = 8

# Initialize with custom vector store path
rag = RAGPipeline(vector_store_path="./my_custom_store")

# Batch ingest multiple documents
pdf_files = ["doc1.pdf", "doc2.pdf", "doc3.pdf"]
results = rag.batch_ingest(pdf_files)

# Query with custom parameters
answer = rag.query(
    "What are the main conclusions?",
    k=5,  # Retrieve top 5 chunks
    include_sources=True
)

# Get system statistics
stats = rag.get_system_stats()
print(f"Total documents: {stats['indexed_documents_count']}")
print(f"Total vectors: {stats['vector_store_stats']['total_vectors']}")
```

### Launch the Streamlit UI

The project ships with a ready-to-use Streamlit interface so non-technical users can upload PDFs and ask questions without writing code.

1. Ensure dependencies are installed and your `.env` file contains a valid `OPENAI_API_KEY`.
2. Start the UI from the project root:
   ```bash
   cd "c:\Users\daoud\OneDrive\Documents\Projects\Retrieval-Augmented Generation (RAG) system\rag_system"
   streamlit run app.py
   ```
3. Open the browser tab (Streamlit launches at `http://localhost:8501` by default).
4. Upload PDFs on the **Documents** tab, then ask questions on the **Questions** tab.
5. Stop the server with `Ctrl+C` when finished.

## ⚙️ Configuration

The system uses a centralized configuration in `config.py`. Key parameters:

```python
# Text chunking
chunk_size: int = 1000      # Characters per chunk
overlap: int = 200          # Overlap between chunks

# Retrieval
top_k: int = 10            # Number of chunks to retrieve

# Models
embedding_model: str = "all-MiniLM-L6-v2"
openai_model: str = "gpt-3.5-turbo"

# Generation
max_tokens: int = 500       # Max response length
temperature: float = 0.1    # Response creativity (0-2)
```

Override defaults via environment variables:
```bash
OPENAI_MODEL=gpt-4
EMBEDDING_MODEL=all-mpnet-base-v2
```

## 🔧 Component Details

### 1. PDF Ingestion (`ingestion.py`)
- Extracts text from PDF files using pypdf
- Handles encrypted, corrupted, and empty PDFs
- Provides detailed logging and error reporting

### 2. Text Chunking (`chunking.py`)
- Splits text into overlapping chunks
- Smart chunking preserves sentence boundaries
- Supports metadata attachment for tracking

### 3. Embeddings (`embeddings.py`)
- Uses sentence-transformers models
- GPU acceleration when available
- Batch processing for efficiency
- Cosine similarity computation

### 4. Vector Store (`vector_store.py`)
- FAISS-based vector indexing
- Multiple index types (flat, IVF, HNSW)
- Persistent storage and loading
- Metadata management

### 5. Retrieval (`retriever.py`)
- Coordinates embedding and search
- Multi-query retrieval
- Reranking capabilities
- Similarity threshold filtering

### 6. Generation (`generator.py`)
- OpenAI API integration
- RAG-optimized prompts
- Source attribution
- Confidence estimation
- Quality validation

### 7. Pipeline (`pipeline.py`)
- End-to-end orchestration
- Batch processing
- System monitoring
- Index management

## 🎯 Usage Examples

### Document Search Without Generation
```python
# Search for relevant chunks without generating answers
results = rag.search_documents("machine learning algorithms", k=5)
for result in results:
    print(f"Score: {result['score']:.3f}")
    print(f"Text: {result['text'][:100]}...")
```

### Confidence-Based Filtering
```python
# Only return high-confidence answers
answer = rag.query("What is the methodology?")
if answer['confidence'] > 0.7:
    print(f"High confidence answer: {answer['answer']}")
else:
    print("Low confidence, may need more context")
```

### Custom Chunking Strategies
```python
from src.chunking import smart_chunk_text

# Use intelligent chunking that preserves structure
chunks = smart_chunk_text(
    text="Your long document text...",
    chunk_size=1200,
    overlap=300
)
```

## 🔍 Troubleshooting

### Common Issues

1. **"No relevant documents found"**
   - Ensure documents are properly ingested
   - Try broader or different query terms
   - Check if PDF text extraction was successful

2. **"OpenAI API key not found"**
   - Set `OPENAI_API_KEY` environment variable
   - Check `.env` file configuration
   - Verify API key is valid and has credits

3. **Memory issues with large documents**
   - Reduce `chunk_size` in config
   - Use smaller embedding models
   - Process documents in smaller batches

4. **Slow embedding generation**
   - GPU acceleration: Install `torch` with CUDA support
   - Use smaller embedding models
   - Reduce batch sizes for memory constraints

### Performance Optimization

1. **For large document collections**:
   ```python
   # Use IVF index for faster search
   config.vector_store_path = "./large_index"
   rag.vector_store.build_index(embeddings, metadata, index_type="ivf_flat")
   ```

2. **For better accuracy**:
   ```python
   # Use larger embedding model
   config.embedding_model = "all-mpnet-base-v2"
   
   # Increase chunk overlap
   config.overlap = 300
   
   # Retrieve more candidates
   config.top_k = 15
   ```

## 🧪 Testing

Run the example script:
```bash
python example.py
```

Test individual components:
```python
# Test PDF ingestion
from src.ingestion import extract_text_from_pdf
text = extract_text_from_pdf("test.pdf")
print(f"Extracted {len(text)} characters")

# Test chunking
from src.chunking import chunk_text
chunks = chunk_text(text, chunk_size=500, overlap=100)
print(f"Created {len(chunks)} chunks")
```

## 🔮 Future Enhancements

- [ ] Support for more document formats (DOCX, TXT, HTML)
- [ ] Multi-modal support (images, tables)
- [ ] Advanced retrieval strategies (hybrid search)
- [ ] Local LLM support (Ollama, Llama.cpp)
- [ ] Web interface for easy interaction
- [ ] Document update and versioning
- [ ] Metadata filtering and faceted search
- [ ] Export/import functionality

## 📄 Dependencies

- **pypdf**: PDF text extraction
- **sentence-transformers**: Text embeddings
- **faiss-cpu**: Vector similarity search
- **openai**: LLM integration
- **python-dotenv**: Environment management
- **numpy**: Numerical computations
- **tqdm**: Progress tracking

## 📝 License

This project is provided as-is for educational and development purposes.

## 🤝 Contributing

Feel free to extend and modify the system for your specific needs. The modular architecture makes it easy to:

- Add new document ingestion formats
- Implement different chunking strategies
- Integrate alternative embedding models
- Add new LLM providers
- Enhance retrieval algorithms

---

**Happy Building! 🚀**