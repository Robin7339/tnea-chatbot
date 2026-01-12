import os
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.document_loaders.csv_loader import CSVLoader

DATA_FOLDER = "data"
documents = []

for file in os.listdir(DATA_FOLDER):
    path = os.path.join(DATA_FOLDER, file)

    if file.lower().endswith(".pdf"):
        documents.extend(PyPDFLoader(path).load())

    elif file.lower().endswith(".csv"):
        documents.extend(
            CSVLoader(path, encoding="cp1252").load()
        )

print("Loaded documents:", len(documents))
