import pytest
import os
import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def test_chunking_constraints():
    """
    Test that the RecursiveCharacterTextSplitter correctly splits large 
    documents into bounds under the block length without destroying words.
    """
    # Create a dummy payload simulating a dense academic text
    dummy_text = "Artificial intelligence (AI) is intelligence demonstrated by machines, " \
                 "unlike the natural intelligence displayed by humans and animals. " * 50
    
    doc = Document(page_content=dummy_text, metadata={"source": "dummy_academic.pdf"})
    
    # Init text splitter simulating app.py's constraints
    chunk_size = 200
    chunk_overlap = 50
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    splits = text_splitter.split_documents([doc])
    
    # Assertions
    assert len(splits) > 1, "The document was not split into multiple chunks"
    
    for split in splits:
        assert len(split.page_content) <= chunk_size, f"Chunk size exceeded limit! Chunk size is {len(split.page_content)}"
        
def test_embedding_and_retrieval():
    """
    Test that the SentenceTransformers HuggingFace embeddings correctly 
    process the text chunks and push them successfully to a FAISS index 
    for similarity search.
    """
    sentences = [
        "The mitochondria is the powerhouse of the cell.",
        "Photosynthesis is a process used by plants to convert light energy into chemical energy.",
        "Albert Einstein developed the theory of relativity."
    ]
    
    # Convert into documents array
    docs = [Document(page_content=s, metadata={"source": f"doc_{i}.pdf"}) for i, s in enumerate(sentences)]
    
    # Instantiate Light-weight model identical to app.py
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Load into FAISS vectorstore
    vector_store = FAISS.from_documents(docs, embeddings)
    
    # Ensure vector store initialization was completed
    assert vector_store.index.ntotal == len(sentences), f"FAISS Index did not load all {len(sentences)} items."
    
    # Query FAISS
    retrieved_docs = vector_store.similarity_search("How do plants make energy?", k=1)
    
    assert len(retrieved_docs) == 1, "FAISS failed to retrieve the document."
    assert "Photosynthesis" in retrieved_docs[0].page_content, "FAISS retrieved semantically incorrect content."
    assert retrieved_docs[0].metadata["source"] == "doc_1.pdf", "Metadata loss occurred during FAISS indexing"
