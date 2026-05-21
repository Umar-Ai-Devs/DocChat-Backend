import os
import json
import numpy as np
import diskcache as dc
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import uuid
from datetime import datetime

load_dotenv()

class SimpleStorage:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SimpleStorage, cls).__new__(cls)
            cache_dir = os.getenv('CACHE_DIR', 'cache')
            os.makedirs(cache_dir, exist_ok=True)
            cls._instance.cache = dc.Cache(cache_dir)
            cls._instance.documents = {}
            cls._instance.embeddings = {}
        return cls._instance
    
    def store_document(self, doc_id: str, content: str, metadata: dict, chunks: List[str], embeddings: np.ndarray):
        self.documents[doc_id] = {
            'content': content,
            'metadata': metadata,
            'chunks': chunks,
            'created_at': datetime.now().isoformat()
        }
        self.embeddings[doc_id] = embeddings.tolist()
        
        # Persist to cache
        self.cache.set(f'doc_{doc_id}', self.documents[doc_id])
        self.cache.set(f'emb_{doc_id}', self.embeddings[doc_id])
    
    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Dict]:
        results = []
        
        for doc_id in self.documents:
            doc_embeddings = np.array(self.embeddings.get(doc_id, []))
            if doc_embeddings.size == 0:
                continue
                
            # Calculate similarities
            similarities = np.dot(doc_embeddings, query_embedding)
            chunks = self.documents[doc_id]['chunks']
            
            for i, (chunk, similarity) in enumerate(zip(chunks, similarities)):
                results.append({
                    'document': {
                        'id': f'{doc_id}_{i}',
                        'document_id': doc_id,
                        'chunk_index': i,
                        'content': chunk,
                        'filename': self.documents[doc_id]['metadata'].get('filename', 'Unknown')
                    },
                    'vector_distance': 1 - similarity
                })
        
        # Sort by similarity
        results.sort(key=lambda x: x['vector_distance'])
        return results[:top_k]
    
    def delete_document(self, doc_id: str):
        if doc_id in self.documents:
            del self.documents[doc_id]
            del self.embeddings[doc_id]
            self.cache.delete(f'doc_{doc_id}')
            self.cache.delete(f'emb_{doc_id}')
    
    def clear_all(self):
        self.documents.clear()
        self.embeddings.clear()
        self.cache.clear()

class SimpleEmbeddingManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SimpleEmbeddingManager, cls).__new__(cls)
            model_name = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
            cls._instance.model = SentenceTransformer(model_name)
            cls._instance.storage = SimpleStorage()
        return cls._instance

    def generate_embedding(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=False)

class SimpleRAGRetriever:
    def __init__(self, top_k: int = 10):
        self.embedding_manager = SimpleEmbeddingManager()
        self.storage = SimpleStorage()
        self.top_k = top_k

    def retrieve(self, query: str, score_threshold: float = -1.0) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.generate_embedding([query])[0]
        results = self.storage.search(query_embedding, self.top_k)
        
        retrieved_docs = []
        for hit in results:
            doc = hit['document']
            score = hit['vector_distance']
            similarity_score = 1 - score
            
            if similarity_score >= score_threshold:
                retrieved_docs.append({
                    "document_id": doc['id'],
                    "content": doc['content'],
                    "metadata": {
                        "filename": doc['filename'],
                        "document_id": doc['document_id'],
                        "chunk_index": doc['chunk_index']
                    },
                    "similarity_score": similarity_score,
                    "distance": score,
                    "rank": len(retrieved_docs) + 1
                })
        
        return retrieved_docs

def simple_process_and_store_document(document: Document, chunk_size: int = 1000, chunk_overlap: int = 200) -> Tuple[int, int]:
    embedding_manager = SimpleEmbeddingManager()
    storage = SimpleStorage()
    
    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\\n\\n", "\\n", " ", ""]
    )
    chunks = text_splitter.split_documents([document])
    
    if not chunks:
        return 0, 0
    
    # Generate embeddings
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_manager.generate_embedding(texts)
    
    # Store document
    doc_id = str(uuid.uuid4())
    storage.store_document(
        doc_id=doc_id,
        content=document.page_content,
        metadata=document.metadata,
        chunks=texts,
        embeddings=embeddings
    )
    
    return len(chunks), embeddings.shape[1] if len(embeddings) > 0 else 0