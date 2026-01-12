"""
TNEA Chatbot Application - Premium Pro Dashboard
A high-end, no-scroll interface for the TNEA RAG Chatbot.
"""
import os
import gradio as gr
from dotenv import load_dotenv

from src.vector_store import VectorStore
from src.rag_chain import RAGChain

# Load environment variables
load_dotenv()

# --- CUSTOM CSS FOR PREMIUM UI ---
CUSTOM_CSS = """
/* Main container: Fixed height, no scroll */
.gradio-container {
    max-width: 100% !important;
    height: 100vh !important;
    overflow: hidden !important;
    background-color: #f3f4f6 !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Fixed Header Styling */
.dashboard-header {
    background: linear-gradient(135deg, #4c51bf 0%, #6b46c1 100%);
    color: white;
    padding: 0 30px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0 !important;
    height: 80px;
    z-index: 1000;
}

.header-left {
    display: flex;
    align-items: center;
    gap: 15px;
}

.header-right {
    display: flex;
    align-items: center;
    gap: 12px;
}

/* Layout Columns */
.main-grid {
    height: calc(100vh - 80px) !important;
    display: flex !important;
    gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

.chat-container {
    flex: 7;
    background: white;
    padding: 25px !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden;
}

.sidebar-container {
    flex: 3;
    background: #fdfdfd;
    border-left: 2px solid #edf2f7;
    padding: 30px 25px !important;
    display: flex !important;
    flex-direction: column !important;
    overflow-y: auto;
}

/* Chatbot Window Styling */
#chatbot-window {
    flex-grow: 1 !important;
    height: 0 !important; 
    min-height: 400px !important;
    border: 1px solid #eef2f7 !important;
    border-radius: 16px !important;
    background: #ffffff !important;
    box-shadow: inset 0 2px 6px rgba(0,0,0,0.03) !important;
    margin-bottom: 20px !important;
}

/* Input Styling */
.message-input textarea {
    border-radius: 12px !important;
    border: 2px solid #e2e8f0 !important;
    padding: 12px 20px !important;
    font-size: 15px !important;
}

/* Professional Sidebar Buttons */
.example-btn {
    text-align: left !important;
    background: #f8fafc !important;
    border: 1px solid #e2e8f0 !important;
    margin-bottom: 12px !important;
    padding: 12px 18px !important;
    color: #475569 !important;
    font-size: 14px !important;
    width: 100% !important;
    border-radius: 12px !important;
    transition: all 0.2s ease !important;
}

.example-btn:hover {
    background: #f1f5f9 !important;
    border-color: #6b46c1 !important;
    color: #6b46c1 !important;
    transform: translateX(5px);
}

/* Header Buttons */
.nav-btn {
    background: rgba(255, 255, 255, 0.15) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    color: white !important;
    border-radius: 10px !important;
    padding: 8px 16px !important;
    font-weight: 600 !important;
}

.primary-nav-btn {
    background: white !important;
    color: #6b46c1 !important;
    border: none !important;
}

/* Status Indicators */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 255, 255, 0.2);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    color: white;
}

.status-dot {
    height: 8px;
    width: 8px;
    background-color: #4ade80;
    border-radius: 50%;
    display: inline-block;
}
"""

def create_chatbot():
    """Initialize the chatbot components"""
    if not os.path.exists("db/chroma"):
        raise FileNotFoundError("Vector database not found!")
    
    vector_store = VectorStore(persist_directory="db/chroma")
    vector_store.load_database()
    rag_chain = RAGChain(vector_store)
    return rag_chain

def chat_interface(message, history, rag_chain):
    """Handle chat messages with history"""
    if not message.strip():
        return "Please enter a question."
    try:
        return rag_chain.chat(message, history=history)
    except Exception as e:
        return f"Error: {str(e)}"

def create_gradio_interface(rag_chain):
    """Create the Pro Dashboard layout"""
    
    with gr.Blocks(title="TNEA Pro Dashboard") as demo:
        
        # --- HEADER ---
        with gr.Row(elem_classes="dashboard-header"):
            with gr.Column(scale=4, elem_classes="header-left"):
                gr.HTML("""
                    <div style='display: flex; align-items: center; gap: 15px;'>
                        <span style='font-size: 2em;'>🎓</span>
                        <div>
                            <h1 style='margin:0; color:white; font-size: 1.5em;'>TNEA Pro Assistant</h1>
                            <div class='status-badge'>
                                <span class='status-dot'></span> AI Memory Active
                            </div>
                        </div>
                    </div>
                """)
            
            with gr.Column(scale=6, elem_classes="header-right"):
                with gr.Row():
                    clear_btn = gr.Button("🗑️ Reset Chat", elem_classes="nav-btn")
                    info_btn = gr.Button("ℹ️ Info", elem_classes="nav-btn")
                    export_btn = gr.Button("💾 Share Chat", elem_classes="nav-btn primary-nav-btn")
        
        # --- BODY ---
        with gr.Row(elem_classes="main-grid"):
            
            # --- LEFT: CHAT ---
            with gr.Column(scale=7, elem_classes="chat-container"):
                chatbot = gr.Chatbot(
                    show_label=False,
                    elem_id="chatbot-window"
                )
                
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="💬 Type your question...",
                        show_label=False,
                        scale=9,
                        container=False,
                        elem_classes="message-input"
                    )
                    submit_btn = gr.Button("Send 🚀", scale=1, variant="primary")
                
                gr.HTML("<div style='text-align: center; color: #94a3b8; font-size: 11px; margin-top: 10px;'>Powered by RAG • Groq • Llama 3.1</div>")

            # --- RIGHT: SIDEBAR ---
            with gr.Column(scale=3, elem_classes="sidebar-container"):
                gr.Markdown("### 💡 Quick Topics")
                
                topics = [
                    "What is TNEA?",
                    "Calculate cutoff for 90, 80, 85",
                    "Top colleges for AIDS",
                    "Engineering counseling procedure",
                    "Required documents",
                    "Last date for choice filling",
                    "Scholarship criteria"
                ]
                
                for topic in topics:
                    btn = gr.Button(topic, elem_classes="example-btn")
                    btn.click(lambda x=topic: x, None, msg)
                
                gr.HTML("""
                    <div style='margin-top: auto; padding: 15px; background: white; border-radius: 12px; border: 1px solid #f1f5f9;'>
                        <h4 style='margin: 0 0 5px 0; color: #6b46c1; font-size: 13px;'>🛡️ Intelligence</h4>
                        <div style='font-size: 12px; color: #475569;'>
                            • Context Aware Memory<br>
                            • Acronym Mapping<br>
                            • Verified Knowledge
                        </div>
                    </div>
                """)

        def respond(message, chat_history):
            if not message.strip(): return chat_history, ""
            bot_message = chat_interface(message, chat_history, rag_chain)
            chat_history.append({"role": "user", "content": message})
            chat_history.append({"role": "assistant", "content": bot_message})
            return chat_history, ""

        msg.submit(respond, [msg, chatbot], [chatbot, msg])
        submit_btn.click(respond, [msg, chatbot], [chatbot, msg])
        clear_btn.click(lambda: [], None, chatbot, queue=False)

    return demo

def main():
    try:
        rag_chain = create_chatbot()
        demo = create_gradio_interface(rag_chain)
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            inbrowser=True,
            css=CUSTOM_CSS,
            theme=gr.themes.Default()
        )
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    main()
