"""
Text Splitter Module
Chunks documents into smaller pieces for better retrieval
"""
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class DocumentChunker:
    """Split documents into chunks for vector database"""
    
    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 200):
        """
        Initialize DocumentChunker
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Overlap between chunks to maintain context
        """
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks
        
        Args:
            documents: List of Document objects to chunk
            
        Returns:
            List of chunked Document objects
        """
        if not documents:
            raise ValueError("No documents provided for chunking!")
        
        chunks = self.splitter.split_documents(documents)
        print(f"✓ Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks


if __name__ == "__main__":
    # Test the chunker
    from data_loader import DataLoader
    
    loader = DataLoader()
    docs = loader.load_documents()
    
    chunker = DocumentChunker()
    chunks = chunker.chunk_documents(docs)
    
    print(f"\nTotal chunks: {len(chunks)}")
    if chunks:
        print(f"Sample chunk (first 200 chars): {chunks[0].page_content[:200]}...")
