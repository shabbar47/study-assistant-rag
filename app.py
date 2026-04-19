import gradio as gr
import os
import fitz  # PyMuPDF
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from huggingface_hub import InferenceClient
from langchain_core.documents import Document

# Load environment variables (like HF_TOKEN) from .env
load_dotenv()

# Global state to hold the vector store
vector_store = None

def process_documents(files):
    global vector_store
    if not files:
        return "No files uploaded."
    
    documents = []
    
    for file in files:
        try:
            # We assume it's a PDF for PyMuPDF
            # Note: file can be a temporary filepath in Gradio 4+ via file.name
            filepath = file.name if hasattr(file, 'name') else file
            doc = fitz.open(filepath)
            text = ""
            for page_num in range(len(doc)):
                page = doc[page_num]
                text += page.get_text()
            
            if text.strip():
                # Add a Document with source metadata
                base_name = os.path.basename(filepath)
                documents.append(Document(page_content=text, metadata={"source": base_name}))
        except Exception as e:
            return f"Error reading {file}: {e}"
            
    if not documents:
        return "Could not extract text from the provided documents. Ensure they are readable PDFs."

    # Chunk the text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=250)
    splits = text_splitter.split_documents(documents)
    
    # Embed the chunks and store in FAISS
    # We use MiniLM as it's lightweight and runs well locally on CPU
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(splits, embeddings)
    
    return f"Successfully processed {len(files)} document(s) into {len(splits)} chunks."

def chat(message, history):
    global vector_store
    hf_token = os.environ.get("HF_TOKEN")
    
    if not hf_token or hf_token == "your_huggingface_access_token_here":
        return "Please set your HF_TOKEN in the .env file. The language model needs this to generate text."
        
    if not vector_store:
        return "Please upload and process a document before asking questions."
        
    try:
        # Normalize the main `message` variable in case Gradio passes multimodal lists/dicts
        normalized_msg = ""
        if isinstance(message, list) or isinstance(message, tuple):
            normalized_msg = " ".join([m.get("text", "") for m in message if isinstance(m, dict) and "text" in m])
        elif isinstance(message, dict):
            normalized_msg = message.get("text", "")
        else:
            normalized_msg = str(message)
        normalized_msg = normalized_msg.strip()
        
        # We use InferenceClient directly because the Langchain wrapper forces 'text-generation'
        # which breaks on modern conversational models via HF Serverless API.
        client = InferenceClient(
            "Qwen/Qwen2.5-7B-Instruct", 
            token=hf_token
        )
        
        # Build the RAG chain functionally
        docs = vector_store.similarity_search(normalized_msg, k=8)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Construct the system message
        system_content = (
            "You are a helpful study assistant. Use the following retrieved context to answer the user's question. "
            "If you don't know the answer based on the context, say that you don't know. "
            "Keep the answer concise and geared towards a student studying the content.\n\n"
            f"Context:\n{context}"
        )
        messages = [{"role": "system", "content": system_content}]
        
        # Add conversation history safely
        for msg in history:
            if isinstance(msg, dict):
                # New Gradio OAI format
                content = msg.get("content", "")
                
                # Extract text if Gradio passes lists/dicts
                if isinstance(content, list) or isinstance(content, tuple):
                    content = " ".join([c.get("text", "") for c in content if isinstance(c, dict) and "text" in c])
                    content = str(content)
                elif not isinstance(content, str):
                    content = str(content)
                    
                if msg.get("role") == "assistant" and content is not None:
                    content = str(content).split("\n\n*Sources:")[0]
                messages.append({"role": msg.get("role", "user"), "content": content})
            else:
                # Old Gradio tuple format
                user_msg, assistant_msg = msg
                
                # Format user message safely
                if isinstance(user_msg, list) or isinstance(user_msg, tuple):
                    user_msg = " ".join([u.get("text", "") for u in user_msg if isinstance(u, dict) and "text" in u])
                if not isinstance(user_msg, str):
                    user_msg = str(user_msg)
                if user_msg:
                    messages.append({"role": "user", "content": user_msg})
                    
                # Format assistant message safely
                if isinstance(assistant_msg, list) or isinstance(assistant_msg, tuple):
                    assistant_msg = " ".join([a.get("text", "") for a in assistant_msg if isinstance(a, dict) and "text" in a])
                if not isinstance(assistant_msg, str):
                    assistant_msg = str(assistant_msg)
                if assistant_msg:
                    clean_assistant = assistant_msg.split("\n\n*Sources:")[0]
                    messages.append({"role": "assistant", "content": clean_assistant})
                    
        # Add the current query
        messages.append({"role": "user", "content": normalized_msg})
        
        # Query the model natively
        hf_response = client.chat_completion(
            messages=messages,
            max_tokens=2048,
            temperature=0.1
        )
        response_text = hf_response.choices[0].message.content
        
        # Give context of where it was retrieved
        sources = set([doc.metadata.get("source", "Unknown") for doc in docs])
        
        return f"{response_text}\n\n*Sources: {', '.join(sources)}*"
    except Exception as e:
        return f"Error querying the language model: {str(e)}\n\n(Tip: Ensure your HF_TOKEN is valid.)"

# GUI Construction
with gr.Blocks(title="Study Assistant RAG Chatbot") as demo:
    gr.Markdown("# Study Assistant Chatbot\nUpload your course materials and ask questions!")
    
    with gr.Row():
        with gr.Column(scale=1):
            file_uploader = gr.File(label="Upload Documents (PDF)", file_count="multiple", file_types=[".pdf"])
            process_btn = gr.Button("Process Documents", variant="primary")
            doc_status = gr.Textbox(label="Status", interactive=False)
        
        with gr.Column(scale=3):
            # Gradio Chat Interface inside Blocks
            gr.ChatInterface(fn=chat)

    # Wire up the document processing button
    process_btn.click(fn=process_documents, inputs=[file_uploader], outputs=[doc_status])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
