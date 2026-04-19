# Study Assistant Chatbot Using Retrieval-Augmented Generation (RAG)

An intelligent, AI-powered Study Assistant developed as a Human-Computer Interaction interface. This application allows students to upload their course materials (PDFs) and ask natural language questions about the content. 

The chatbot utilizes Retrieval-Augmented Generation (RAG) to fetch highly relevant paragraphs directly from your documents and uses large language models to construct accurate, context-aware answers.

## Features
* **PDF Document Parsing**: Rapidly streams and extracts text from multiple PDF course material uploads.
* **Semantic Search**: Text is instantly vectorized and stored in a local FAISS database, enabling meaning-based search instead of strict keyword matching.
* **Open-Source LLMs**: Natively connects to the Hugging Face Free-Tier Serverless Inference API, relying on `Qwen/Qwen2.5-7B-Instruct` for exceptionally fast and capable natural language reasoning.
* **Dynamic Multi-Turn Memory**: Capable of remembering previous interactions to answer follow-up questions contextually.
* **Source Validation**: The assistant actively discloses which source files it used to generate its answers.

---

## 🛠️ Installation

**1. Clone or Download the Repository**
Navigate to the project folder via your terminal.
```bash
cd study_assistant
```

**2. Setup a Python Virtual Environment**
Ensure you are using Python 3.10 or newer.
```bash
python -m venv venv
```
Activate the environment:
* Windows: `.\venv\Scripts\activate`
* Mac/Linux: `source venv/bin/activate`

**3. Install Dependencies**
```bash
pip install -r requirements.txt
```

---

## 🔑 HuggingFace Token Setup
This chatbot communicates with HuggingFace's public Serverless Application Protocol to do natural language generation. You need a free API token to interact with it.

1. Go to [HuggingFace Settings: Tokens](https://huggingface.co/settings/tokens) and generate a **Read** token.
2. Inside this project folder, rename `.env.example` to `.env`.
3. Open `.env` and paste your token so the file looks like:
   `HF_TOKEN=hf_abc123YOURTOKEN...`

---

## 🚀 How to Run

After installing dependencies and configuring your HuggingFace Token, boot up the local application using:

```bash
python app.py
```

* The Python server will initialize background models (like sentence-transformers) which may take up to 20 seconds.
* Once running, open your web browser and navigate to the local link automatically provided (default: **http://127.0.0.1:7860/**).
* Simply drag and drop your PDFs onto the left-hand panel, click **Process Documents**, and begin chatting! 

---

## Technical Stack
* **UI Interface**: [Gradio](https://www.gradio.app/)
* **Document Extraction**: [PyMuPDF (fitz)](https://pymupdf.readthedocs.io/)
* **Vector Store & Embeddings**: [FAISS](https://faiss.ai/) & `sentence-transformers/all-MiniLM-L6-v2`
* **Text Chunking**: [LangChain](https://www.langchain.com/) `RecursiveCharacterTextSplitter`
* **Inference Endpoint**: `huggingface_hub` `InferenceClient` 
* **Language Model**: `Qwen/Qwen2.5-7B-Instruct`
