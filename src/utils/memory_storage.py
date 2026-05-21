import os
import numpy as np
import typesense
import diskcache as dc
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.models.database import db, Document as DocModel, DocumentChunk
from dotenv import load_dotenv

load_dotenv()

class CacheManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(CacheManager, cls).__new__(cls)
            cache_dir = os.getenv('CACHE_DIR', 'cache')
            cache_size = int(os.getenv('CACHE_SIZE_LIMIT', 1073741824))  # 1GB
            os.makedirs(cache_dir, exist_ok=True)
            cls._instance.cache = dc.Cache(cache_dir, size_limit=cache_size)
        return cls._instance
    
    def get(self, key: str):
        return self.cache.get(key)
    
    def set(self, key: str, value, expire=None):
        return self.cache.set(key, value, expire=expire)
    
    def delete(self, key: str):
        return self.cache.delete(key)
    
    def clear(self):
        return self.cache.clear()

class EmbeddingManager:
    _instance = None

    def __new__(cls, model_name: str = None):
        if cls._instance is None:
            cls._instance = super(EmbeddingManager, cls).__new__(cls)
            model_name = model_name or os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
            cls._instance.model = SentenceTransformer(model_name)
            cls._instance.cache = CacheManager()
        return cls._instance

    def generate_embedding(self, texts: List[str]) -> np.ndarray:
        # Check cache first
        cache_key = f"embeddings_{hash(str(texts))}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Cache embeddings
        self.cache.set(cache_key, embeddings, expire=3600)  # 1 hour
        return embeddings

class TypesenseVectorStore:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(TypesenseVectorStore, cls).__new__(cls)
            cls._instance.client = typesense.Client({
                'nodes': [{
                    'host': os.getenv('TYPESENSE_HOST', 'localhost'),
                    'port': os.getenv('TYPESENSE_PORT', '8108'),
                    'protocol': os.getenv('TYPESENSE_PROTOCOL', 'http')
                }],
                'api_key': os.getenv('TYPESENSE_API_KEY', 'xyz'),
                'connection_timeout_seconds': 2
            })
            cls._instance._ensure_collection()
        return cls._instance
    
    def _ensure_collection(self):
        collection_name = 'document_embeddings'
        schema = {
            'name': collection_name,
            'fields': [
                {'name': 'id', 'type': 'string'},
                {'name': 'document_id', 'type': 'string'},
                {'name': 'chunk_index', 'type': 'int32'},
                {'name': 'content', 'type': 'string'},
                {'name': 'filename', 'type': 'string'},
                {'name': 'embedding', 'type': 'float[]', 'num_dim': 384}
            ]
        }
        
        try:
            self.client.collections[collection_name].retrieve()
        except:
            self.client.collections.create(schema)
        
        self.collection_name = collection_name
    
    def add_embeddings(self, chunks: List[DocumentChunk], embeddings: np.ndarray):
        documents = []
        for chunk, embedding in zip(chunks, embeddings):
            doc = {
                'id': chunk.id,
                'document_id': chunk.document_id,
                'chunk_index': chunk.chunk_index,
                'content': chunk.content,
                'filename': chunk.document.filename,
                'embedding': embedding.tolist()
            }
            documents.append(doc)
        
        # Batch insert
        self.client.collections[self.collection_name].documents.import_(documents)
    
    def search(self, query_embedding: np.ndarray, limit: int = 10) -> List[Dict]:
        search_params = {
            'q': '*',
            'vector_query': f'embedding:([{",".join(map(str, query_embedding.tolist()))}], k:{limit})',
            'per_page': limit
        }
        
        results = self.client.collections[self.collection_name].documents.search(search_params)
        return results['hits']
    
    def delete_by_document_id(self, document_id: str):
        filter_by = f'document_id:={document_id}'
        self.client.collections[self.collection_name].documents.delete({'filter_by': filter_by})
    
    def clear_all(self):
        try:
            self.client.collections[self.collection_name].delete()
            self._ensure_collection()
        except:
            pass

class MemoryRAGRetriever:
    def __init__(self, top_k: int = 10):
        self.embedding_manager = EmbeddingManager()
        self.vector_store = TypesenseVectorStore()
        self.cache = CacheManager()
        self.top_k = top_k

    def retrieve(self, query: str, score_threshold: float = -1.0) -> List[Dict[str, Any]]:
        # Check cache first
        cache_key = f"query_{hash(query)}_{self.top_k}"
        cached_results = self.cache.get(cache_key)
        if cached_results:
            return cached_results
        
        # Generate query embedding
        query_embedding = self.embedding_manager.generate_embedding([query])[0]
        
        # Search in Typesense
        results = self.vector_store.search(query_embedding, self.top_k)
        
        retrieved_docs = []
        for hit in results:
            doc = hit['document']
            score = hit['vector_distance']
            similarity_score = 1 - score  # Convert distance to similarity
            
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
        
        # Cache results
        self.cache.set(cache_key, retrieved_docs, expire=300)  # 5 minutes
        return retrieved_docs

def process_and_store_document(document: Document, doc_model: DocModel, chunk_size: int = 1000, chunk_overlap: int = 200) -> Tuple[int, int]:
    embedding_manager = EmbeddingManager()
    vector_store = TypesenseVectorStore()
    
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
    
    # Create database chunks
    db_chunks = []
    for i, chunk in enumerate(chunks):
        db_chunk = DocumentChunk(
            document_id=doc_model.id,
            chunk_index=i,
            content=chunk.page_content,
            content_length=len(chunk.page_content)
        )
        db.session.add(db_chunk)
        db_chunks.append(db_chunk)
    
    db.session.flush()  # Get IDs
    
    # Generate embeddings
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_manager.generate_embedding(texts)
    
    # Store in Typesense
    vector_store.add_embeddings(db_chunks, embeddings)
    
    # Update chunk count
    doc_model.chunks_created = len(chunks)
    db.session.commit()
    
    return len(chunks), embeddings.shape[1] if len(embeddings) > 0 else 0