"""
Data Loader Module
Loads PDF and CSV files from the data folder
"""
import os
from typing import List
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_core.documents import Document


class DataLoader:
    """Load documents from PDF and CSV files"""
    
    def __init__(self, data_folder: str = "data"):
        """
        Initialize DataLoader
        
        Args:
            data_folder: Path to the folder containing data files
        """
        self.data_folder = data_folder
        
    def load_documents(self) -> List[Document]:
        """
        Load all PDF and CSV documents from the data folder
        
        Returns:
            List of Document objects
        """
        documents = []
        
        if not os.path.exists(self.data_folder):
            raise FileNotFoundError(f"Data folder '{self.data_folder}' not found!")
        
        for file in os.listdir(self.data_folder):
            path = os.path.join(self.data_folder, file)
            
            if file.lower().endswith(".pdf"):
                print(f"Loading PDF: {file}")
                documents.extend(PyPDFLoader(path).load())
            
            elif file.lower().endswith(".csv"):
                print(f"Loading CSV: {file}")
                documents.extend(
                    CSVLoader(path, encoding="cp1252").load()
                )
        
        print(f"✓ Loaded {len(documents)} documents from {len(os.listdir(self.data_folder))} files")
        return documents


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader()
    docs = loader.load_documents()
    print(f"\nTotal documents: {len(docs)}")
    if docs:
        print(f"Sample document content (first 200 chars): {docs[0].page_content[:200]}...")
