!pip install langchain==0.1.16
!pip install langchain-community==0.0.36
!pip install langchain-core==0.1.46
!pip install pydantic==1.10.13
!pip install sentence-transformers

from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1024,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)
print("Chunks:", len(chunks))
