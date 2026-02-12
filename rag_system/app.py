"""
Streamlit UI for the RAG System.

A simple web interface for uploading PDFs, ingesting documents,
and asking questions with AI-powered answers.
"""

import streamlit as st
import tempfile
import os
from pathlib import Path
import sys

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src import RAGPipeline


def initialize_rag():
    """Initialize the RAG system with session state."""
    if 'rag' not in st.session_state:
        try:
            with st.spinner('🚀 Initializing RAG system...'):
                st.session_state.rag = RAGPipeline()
            st.success('✅ RAG system initialized successfully!')
        except Exception as e:
            st.error(f'❌ Failed to initialize RAG system: {str(e)}')
            st.info('💡 Make sure your OpenAI API key is set in the .env file')
            return False
    return True


def display_stats():
    """Display system statistics in the sidebar."""
    if 'rag' in st.session_state:
        stats = st.session_state.rag.get_system_stats()
        
        st.sidebar.markdown("### 📊 System Statistics")
        st.sidebar.metric("Documents Indexed", stats['indexed_documents_count'])
        
        if stats.get('vector_store_stats'):
            st.sidebar.metric("Total Chunks", stats['vector_store_stats']['total_vectors'])
            st.sidebar.metric("Embedding Dimension", stats['vector_store_stats']['embedding_dim'])
        
        # Display indexed documents
        if stats['indexed_documents']:
            st.sidebar.markdown("### 📚 Indexed Documents")
            for doc in stats['indexed_documents']:
                st.sidebar.write(f"📄 {doc['filename']}")
                st.sidebar.caption(f"{doc['chunks']} chunks • {doc['ingestion_date'][:10]}")


def upload_and_process_pdf():
    """Handle PDF upload and processing."""
    st.markdown("### 📁 Document Upload")
    
    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=['pdf'],
        help="Select a PDF file to add to your knowledge base"
    )
    
    if uploaded_file is not None:
        # Display file info
        st.write(f"**File:** {uploaded_file.name}")
        st.write(f"**Size:** {uploaded_file.size:,} bytes")
        
        if st.button("🔄 Process Document", type="primary"):
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    tmp_file_path = tmp_file.name
                
                # Process the document
                with st.spinner('📖 Extracting text and generating embeddings...'):
                    result = st.session_state.rag.ingest(
                        tmp_file_path,
                        metadata={'filename': uploaded_file.name}
                    )
                
                # Clean up temp file
                os.unlink(tmp_file_path)
                
                # Display results
                st.success('✅ Document processed successfully!')
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Text Length", f"{result['text_length']:,} chars")
                with col2:
                    st.metric("Chunks Created", result['chunks_created'])
                with col3:
                    st.metric("Total Vectors", result['total_vectors_in_store'])
                
            except Exception as e:
                st.error(f'❌ Error processing document: {str(e)}')
            finally:
                # Ensure temp file is cleaned up
                if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
                    os.unlink(tmp_file_path)


def query_interface():
    """Handle question asking and answer display."""
    st.markdown("### 🤔 Ask Questions")
    
    # Check if any documents are indexed
    if 'rag' in st.session_state:
        stats = st.session_state.rag.get_system_stats()
        if stats['indexed_documents_count'] == 0:
            st.info("📝 Please upload and process a document first to ask questions.")
            return
    
    # Query input
    query = st.text_input(
        "What would you like to know?",
        placeholder="Enter your question here...",
        help="Ask questions about the uploaded documents"
    )
    
    # Advanced options
    with st.expander("⚙️ Advanced Options"):
        col1, col2 = st.columns(2)
        with col1:
            k = st.slider("Number of chunks to retrieve", 1, 20, 5)
        with col2:
            include_sources = st.checkbox("Show source chunks", value=True)
    
    if st.button("🔍 Get Answer", type="primary") and query.strip():
        try:
            with st.spinner('🤖 Generating answer...'):
                result = st.session_state.rag.query(
                    query,
                    k=k,
                    include_sources=include_sources
                )
            
            # Display answer
            st.markdown("### 💬 Answer")
            st.write(result['answer'])
            
            # Display confidence and metadata
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Confidence", f"{result['confidence']:.2f}")
            with col2:
                st.metric("Sources Used", len(result['sources']))
            with col3:
                st.metric("Has Answer", "Yes" if result['has_answer'] else "No")
            
            # Display sources if requested
            if include_sources and result['sources']:
                st.markdown("### 📚 Source Chunks")
                for i, source in enumerate(result['sources'], 1):
                    with st.expander(f"Source {i} (Score: {source['similarity_score']:.3f})"):
                        st.write(source['text'])
                        st.caption(f"Chunk ID: {source['chunk_id']} • Source: {source['source']}")
        
        except Exception as e:
            st.error(f'❌ Error generating answer: {str(e)}')


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="RAG System",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Title and description
    st.title("🤖 RAG System")
    st.markdown("**Retrieval-Augmented Generation for PDF Documents**")
    st.markdown("Upload PDF documents and ask questions to get AI-powered answers based on your documents.")
    
    # Initialize RAG system
    if not initialize_rag():
        st.stop()
    
    # Sidebar with stats
    display_stats()
    
    # Main interface tabs
    tab1, tab2, tab3 = st.tabs(["📁 Documents", "🤔 Questions", "ℹ️ About"])
    
    with tab1:
        upload_and_process_pdf()
    
    with tab2:
        query_interface()
    
    with tab3:
        st.markdown("""
        ### About This RAG System
        
        This application demonstrates a complete **Retrieval-Augmented Generation (RAG)** system built with:
        
        - **PDF Processing**: Extract text from uploaded PDF documents
        - **Smart Chunking**: Split documents into overlapping chunks for better context
        - **Embeddings**: Generate vector embeddings using sentence-transformers (all-MiniLM-L6-v2)
        - **Vector Search**: Use FAISS for efficient similarity search
        - **AI Generation**: Generate answers using OpenAI's GPT models
        
        #### How It Works:
        1. **Upload** a PDF document
        2. **Process** the document to create searchable chunks  
        3. **Ask** questions about the content
        4. **Get** AI-generated answers based on relevant document chunks
        
        #### Features:
        - ✅ Modular architecture with clean separation of concerns
        - ✅ Production-ready with comprehensive error handling
        - ✅ Source attribution for all answers
        - ✅ Confidence scoring
        - ✅ Configurable retrieval parameters
        
        #### Technical Details:
        - **Embedding Model**: all-MiniLM-L6-v2 (384 dimensions)
        - **Vector Store**: FAISS CPU
        - **Generation Model**: OpenAI GPT-3.5-turbo
        - **Chunk Size**: 1000 characters with 200 character overlap
        """)
        
        # System info
        if 'rag' in st.session_state:
            st.markdown("#### Current Configuration")
            stats = st.session_state.rag.get_system_stats()
            if stats.get('retrieval_stats'):
                st.code(f"""
Embedding Model: {stats['retrieval_stats']['embedding_model']}
Embedding Dimension: {stats['retrieval_stats']['embedding_dimension']}
Device: {stats['retrieval_stats']['device']}
Generation Model: {stats['generator_model']}
                """)


if __name__ == "__main__":
    main()