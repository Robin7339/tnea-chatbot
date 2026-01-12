"""
RAG Chain Module
Combines vector search with LLM for question answering
"""
import os
from typing import List, Dict
import pandas as pd
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

from src.vector_store import VectorStore


class RAGChain:
    """RAG-based question answering system"""
    
    def __init__(
        self, 
        vector_store: VectorStore,
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0.0,
        max_tokens: int = 500
    ):
        """
        Initialize RAG Chain
        
        Args:
            vector_store: VectorStore instance for document retrieval
            model_name: Name of the Groq model to use
            temperature: LLM temperature (0 = deterministic)
            max_tokens: Maximum tokens in response
        """
        load_dotenv()
        
        # Verify API key
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found! Please set it in .env file or environment variables."
            )
        
        self.vector_store = vector_store
        
        # Initialize Groq LLM
        self.llm = ChatGroq(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=None,
            max_retries=2,
        )
        
        # Enhanced System Prompt with "Domain Knowledge"
        self.system_prompt = (
            "You are a highly intelligent TNEA (Tamil Nadu Engineering Admissions) Expert. "
            "Your goal is to provide 100% accurate, document-grounded information. "
            "\n\n--- DOMAIN KNOWLEDGE ---\n"
            "- TNEA Cutoff Formula: (Mathematics) + (Physics / 2) + (Chemistry / 2). Total out of 200. "
            "- 'AIDS' refers to 'Artificial Intelligence and Data Science'. "
            "- 'CS' or 'CSE' refers to 'Computer Science and Engineering'. "
            "- 'ECE' refers to 'Electronics and Communication Engineering'. "
            "\n\n--- INSTRUCTIONS ---\n"
            "1. Use the provided Context and Chat History to answer. "
            "2. If the cutoff calculation is asked, use the formula above if the marks are provided. "
            "3. If the answer is not in the context, but is part of the standard TNEA formula/acronyms provided above, use that knowledge. "
            "4. Be professional, concise, and helpful."
        )
        
        # Acronym mapping for query expansion
        self.acronyms = {
            "aids": "Artificial Intelligence and Data Science",
            "cse": "Computer Science and Engineering",
            "ece": "Electronics and Communication Engineering",
            "it": "Information Technology",
            "eee": "Electrical and Electronics Engineering",
            "tfc": "TNEA Facilitation Center",
            "aiml": "Artificial Intelligence and Machine Learning"
        }

    def _expand_query(self, query: str) -> str:
        """Expand acronyms in the query for better retrieval"""
        expanded = query.lower()
        for acronym, full_form in self.acronyms.items():
            if acronym in expanded.split():
                expanded = expanded.replace(acronym, f"{acronym} ({full_form})")
        return expanded

    def retrieve_context(self, question: str, k: int = 7) -> str:
        """
        Retrieve relevant context from vector store with query expansion
        """
        # Expand acronyms for better search
        search_query = self._expand_query(question)
        
        # Get relevant documents
        docs = self.vector_store.similarity_search(search_query, k=k)
        
        # Create DataFrame
        docs_df = pd.DataFrame(
            [
                (
                    question, 
                    doc[0].page_content, 
                    doc[0].metadata.get('source', 'Unknown'), 
                    doc[0].metadata.get('page', 'N/A'), 
                    doc[1]
                ) 
                for doc in docs
            ],
            columns=['query', 'paragraph', 'document', 'page_number', 'relevant_score']
        )
        
        context = "\n\n".join(docs_df['paragraph'])
        return context, docs_df
    
    def answer_question(self, question: str, history: List[Dict] = None, k: int = 7) -> Dict[str, any]:
        """
        Answer a question using RAG with Chat History
        """
        # Retrieve relevant context
        context, docs_df = self.retrieve_context(question, k=k)
        
        # Prepare chat history context
        history_context = ""
        if history:
            # Use last 3 turns for context to keep it concise
            recent_history = history[-3:]
            history_context = "\n".join([f"{m['role']}: {m['content']}" for m in recent_history])
        
        # Create messages for the LLM
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=(
                f"CHAT HISTORY:\n{history_context}\n\n"
                f"DOCUMENT CONTEXT:\n{context}\n\n"
                f"USER QUESTION: {question}"
            ))
        ]
        
        # Get response from LLM
        response = self.llm.invoke(messages)
        
        return {
            "question": question,
            "answer": response.content,
            "context": context,
            "source_documents": docs_df.to_dict('records')
        }
    
    def chat(self, question: str, history: List[Dict] = None) -> str:
        """
        Chat interface with memory support
        """
        result = self.answer_question(question, history=history)
        return result["answer"]


if __name__ == "__main__":
    # Test RAG chain
    from vector_store import VectorStore
    
    # Load vector store
    vector_store = VectorStore()
    vector_store.load_database()
    
    # Create RAG chain
    rag = RAGChain(vector_store)
    
    # Test questions
    questions = [
        "What is TNEA?",
        "How are cutoff marks calculated?",
        "Explain the counselling process",
        "What documents are required for admission?"
    ]
    
    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print(f"{'='*60}")
        answer = rag.chat(q)
        print(f"A: {answer}")
