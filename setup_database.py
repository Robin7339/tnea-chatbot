"""
Setup Script
Run this script once to create the vector database from your data files
"""
from src.data_loader import DataLoader
from src.text_splitter import DocumentChunker
from src.vector_store import VectorStore


def setup_vector_database():
    """Create vector database from data files"""
    
    print("=" * 60)
    print("TNEA Chatbot - Vector Database Setup")
    print("=" * 60)
    
    # Step 1: Load documents
    print("\n[Step 1/3] Loading documents...")
    loader = DataLoader(data_folder="data")
    documents = loader.load_documents()
    
    # Step 2: Chunk documents
    print("\n[Step 2/3] Chunking documents...")
    chunker = DocumentChunker(chunk_size=1024, chunk_overlap=200)
    chunks = chunker.chunk_documents(documents)
    
    # Step 3: Create vector database
    print("\n[Step 3/3] Creating vector database...")
    vector_store = VectorStore(persist_directory="db/chroma")
    vector_store.create_database(chunks)
    
    print("\n" + "=" * 60)
    print("✓ Setup completed successfully!")
    print("=" * 60)
    print("\nYou can now run the chatbot using: python app.py")
    

if __name__ == "__main__":
    setup_vector_database()
