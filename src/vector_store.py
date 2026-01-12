"""
Vector Store Module
Handles embedding and vector database operations
"""
import os
from typing import List, Tuple
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


class VectorStore:
    """Manage vector database for document retrieval"""
    
    def __init__(
        self, 
        persist_directory: str = "db/chroma",
        embedding_model: str = "intfloat/multilingual-e5-large"
    ):
        """
        Initialize VectorStore
        
        Args:
            persist_directory: Directory to store the vector database
            embedding_model: HuggingFace model name for embeddings
        """
        self.persist_directory = persist_directory
        self.embedding_model_name = embedding_model
        
        print(f"Loading embedding model: {embedding_model}...")
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectordb = None
    
    def create_database(self, chunks: List[Document]) -> None:
        """
        Create vector database from document chunks
        
        Args:
            chunks: List of chunked Document objects
        """
        if not chunks:
            raise ValueError("No chunks provided for database creation!")
        
        print(f"Creating vector database with {len(chunks)} chunks...")
        
        # Create directory if it doesn't exist
        os.makedirs(self.persist_directory, exist_ok=True)
        
        self.vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
        )
        
        print(f"✓ Vector database created at '{self.persist_directory}'")
    
    def load_database(self) -> None:
        """Load existing vector database"""
        if not os.path.exists(self.persist_directory):
            raise FileNotFoundError(
                f"Vector database not found at '{self.persist_directory}'. "
                "Please create it first using create_database()."
            )
        
        print(f"Loading vector database from '{self.persist_directory}'...")
        self.vectordb = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        print("✓ Vector database loaded successfully")
    
    def similarity_search(
        self, 
        query: str, 
        k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (Document, score) tuples
        """
        if self.vectordb is None:
            raise ValueError("Vector database not initialized. Call create_database() or load_database() first.")
        
        results = self.vectordb.similarity_search_with_score(query, k=k)
        return results
    
    def max_marginal_relevance_search(
        self, 
        query: str, 
        k: int = 3, 
        fetch_k: int = 10
    ) -> List[Document]:
        """
        Search using Maximum Marginal Relevance for diversity
        
        Args:
            query: Search query
            k: Number of results to return
            fetch_k: Number of documents to fetch before MMR
            
        Returns:
            List of Document objects
        """
        if self.vectordb is None:
            raise ValueError("Vector database not initialized.")
        
        results = self.vectordb.max_marginal_relevance_search(
            query, 
            k=k, 
            fetch_k=fetch_k
        )
        return results


if __name__ == "__main__":
    # Test vector store
    from data_loader import DataLoader
    from text_splitter import DocumentChunker
    
    # Load and chunk documents
    loader = DataLoader()
    docs = loader.load_documents()
    
    chunker = DocumentChunker()
    chunks = chunker.chunk_documents(docs)
    
    # Create vector store
    vector_store = VectorStore()
    vector_store.create_database(chunks)
    
    # Test search
    query = "how cutoff marks calculated"
    results = vector_store.similarity_search(query, k=3)
    
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"{'='*60}")
    for i, (doc, score) in enumerate(results, 1):
        print(f"\nResult {i} (Score: {score:.4f}):")
        print(f"Content: {doc.page_content[:200]}...")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
