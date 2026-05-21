import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
import os
import uuid
from typing import List, Dict, Any, Tuple, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class EmbeddingManager:
    _instance = None

    def __new__(cls, model_name: str = 'all-MiniLM-L6-v2'):
        if cls._instance is None:
            cls._instance = super(EmbeddingManager, cls).__new__(cls)
            cls._instance.model = SentenceTransformer(model_name)
        return cls._instance

    def generate_embedding(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings

class VectorStore:
    _instance = None

    def __new__(cls, collection_name: str = 'pdf_documents', persist_directory: str = 'data/vector_store'):
        if cls._instance is None:
            cls._instance = super(VectorStore, cls).__new__(cls)
            os.makedirs(persist_directory, exist_ok=True)
            cls._instance.client = chromadb.PersistentClient(path=persist_directory)
            cls._instance.collection = cls._instance.client.get_or_create_collection(name=collection_name)
        return cls._instance
    
    def add_embeddings(self, documents: List[Document], embeddings: np.ndarray) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("The number of documents must match the number of embeddings.")
        
        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())
        
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text,
            )
        except Exception as e:
            print(f"Error adding documents to collection: {e}")
            raise

class RAGRetriever:
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager, top_k: int = 5):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.top_k = top_k

    def retrieve(self, query: str, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.generate_embedding([query])[0]
        
        # Convert numpy array to list for ChromaDB
        query_embedding_list = query_embedding.tolist()

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding_list],
            n_results=self.top_k,
        )

        retrieved_docs = []

        if results and results['ids'][0]:
            document_ids = results['ids'][0]
            documents_content = results['documents'][0]
            document_metadatas = results['metadatas'][0]
            document_scores = results['distances'][0]

            for i, (doc_id, doc_content, doc_meta, score) in enumerate(zip(document_ids, documents_content, document_metadatas, document_scores)):
                similarity_score = 1 - score

                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        "document_id": doc_id,
                        "content": doc_content,
                        "metadata": doc_meta,
                        "similarity_score": similarity_score,
                        "distance": score,
                        "rank": i + 1
                    })

        return retrieved_docs

def process_and_store_document(document: Document, chunk_size: int = 1000, chunk_overlap: int = 200) -> Tuple[int, int]:
    """
    Splits a document into chunks, generates embeddings, and stores them in the vector store.
    Returns (chunks_created, embedding_dimension).
    """
    embedding_manager = EmbeddingManager()
    vector_store = VectorStore()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents([document])
    
    if not chunks:
        return 0, 0

    # Generate embeddings
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_manager.generate_embedding(texts)
    
    # Store in vector database
    vector_store.add_embeddings(chunks, embeddings)
    
    return len(chunks), embeddings.shape[1] if len(embeddings) > 0 else 0
