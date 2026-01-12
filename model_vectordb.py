from langchain_community.embeddings import HuggingFaceEmbeddings
all_minilm_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
multilingual_embeddings = HuggingFaceEmbeddings(model_name='intfloat/multilingual-e5-large')

!pip install chromadb --quiet
from langchain.vectorstores import Chroma
persist_directory = "/db/chroma/"
vectordb = Chroma.from_documents(
    documents= chunks,
    embedding=multilingual_embeddings,
    persist_directory=persist_directory,
)
q = "how cutoff marks calculated"
vectordb.similarity_search(q, k=3)
vectordb.max_marginal_relevance_search(q, k=3, fetch_k=10)