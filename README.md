# 🎓 TNEA Chatbot with RAG

A Retrieval-Augmented Generation (RAG) chatbot for answering questions about Tamil Nadu Engineering Admissions (TNEA).

## 📁 Project Structure

```
TNEA-chatbot/
├── data/                           # Data files (PDFs, CSVs)
│   ├── INFORMATION BROCHURE.pdf
│   ├── tnea_counsellinh_procedure.pdf
│   ├── _tnea_2024_cutoff.csv
│   └── ...
├── db/                            # Vector database (created after setup)
│   └── chroma/
├── src/                           # Source code modules
│   ├── __init__.py
│   ├── data_loader.py            # Load PDF and CSV files
│   ├── text_splitter.py          # Chunk documents
│   ├── vector_store.py           # Manage embeddings & vector DB
│   └── rag_chain.py              # RAG question-answering system
├── app.py                        # Gradio web interface
├── setup_database.py             # Setup script (run once)
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variables template
└── README.md                     # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment Variables

1. Copy the `.env.example` file to `.env`:
   ```bash
   copy .env.example .env
   ```

2. Get your Groq API key from [console.groq.com](https://console.groq.com/)

3. Edit `.env` and add your API key:
   ```
   GROQ_API_KEY=your_actual_api_key_here
   ```

### 3. Create Vector Database

Run the setup script once to process your data files:

```bash
python setup_database.py
```

This will:
- Load all PDF and CSV files from the `data/` folder
- Chunk the documents into smaller pieces
- Create embeddings using HuggingFace models
- Store everything in a ChromaDB vector database

### 4. Run the Chatbot

```bash
python app.py
```

The Gradio interface will open at: `http://localhost:7860`

## 💡 How It Works

### RAG Pipeline

1. **Document Loading** (`data_loader.py`)
   - Loads PDF and CSV files from the `data/` folder
   - Extracts text and metadata

2. **Text Chunking** (`text_splitter.py`)
   - Splits documents into smaller chunks (1024 chars)
   - Maintains context with 200 char overlap

3. **Vector Store** (`vector_store.py`)
   - Creates embeddings using `intfloat/multilingual-e5-large`
   - Stores in ChromaDB for fast similarity search

4. **RAG Chain** (`rag_chain.py`)
   - Retrieves relevant context based on user question
   - Sends context + question to Groq LLM (Llama 3.1)
   - Returns accurate, context-grounded answers

## 🎯 Features

- ✅ **RAG-based QA**: Answers grounded in actual TNEA documents
- ✅ **Multi-format support**: Handles PDFs and CSVs
- ✅ **Semantic search**: Uses multilingual embeddings for better retrieval
- ✅ **Web interface**: Clean Gradio UI for easy interaction
- ✅ **Modular design**: Easy to extend and customize
- ✅ **Error handling**: Graceful handling of missing data/API keys

## 🛠️ Customization

### Change Embedding Model

Edit `src/vector_store.py`:
```python
vector_store = VectorStore(
    embedding_model="all-MiniLM-L6-v2"  # Faster, smaller model
)
```

### Change LLM Model

Edit `src/rag_chain.py`:
```python
rag = RAGChain(
    vector_store,
    model_name="llama-3.1-70b-versatile",  # More powerful model
    temperature=0.2,
    max_tokens=1000
)
```

### Adjust Chunk Size

Edit `setup_database.py`:
```python
chunker = DocumentChunker(
    chunk_size=512,      # Smaller chunks
    chunk_overlap=100    # Less overlap
)
```

## 📝 Adding New Data

1. Place PDF or CSV files in the `data/` folder
2. Re-run the setup script:
   ```bash
   python setup_database.py
   ```

## 🐛 Troubleshooting

### Vector database not found
```
Run: python setup_database.py
```

### GROQ_API_KEY not found
```
1. Copy .env.example to .env
2. Add your API key to .env
```

### Out of memory during setup
```
Reduce chunk_size or process fewer files at once
```

## 📚 Technologies Used

- **LangChain**: RAG framework
- **ChromaDB**: Vector database
- **HuggingFace**: Embedding models
- **Groq**: Fast LLM inference (Llama 3.1)
- **Gradio**: Web interface

## 📄 License

MIT License

## 🤝 Contributing

Contributions welcome! Please open an issue or submit a pull request.
