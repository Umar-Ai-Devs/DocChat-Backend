from flask import Blueprint, request, jsonify
from src.utils.embedding_util import EmbeddingManager, VectorStore, RAGRetriever, process_and_store_document
from langchain_core.documents import Document

embedding_bp = Blueprint('embedding', __name__)

@embedding_bp.route('/generate-embeddings', methods=['POST'])
def generate_embeddings():
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Text is required'}), 400
        
        text = data['text']
        metadata = data.get('metadata', {})
        
        # Create document
        document = Document(
            page_content=text,
            metadata=metadata
        )
        
        # Process and store using the centralized helper
        chunks_created, embedding_dim = process_and_store_document(document)
        
        return jsonify({
            'message': 'Embeddings generated and stored successfully',
            'chunks_created': chunks_created,
            'embedding_dimension': embedding_dim
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@embedding_bp.route('/search', methods=['POST'])
def search_embeddings():
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({'error': 'Query is required'}), 400
        
        query = data['query']
        top_k = data.get('top_k', 5)
        score_threshold = data.get('score_threshold', 0.0)
        
        # Use RAGRetriever for search
        embedding_manager = EmbeddingManager()
        vector_store = VectorStore()
        rag_retriever = RAGRetriever(vector_store, embedding_manager, top_k=top_k)
        
        retrieved_docs = rag_retriever.retrieve(query, score_threshold=score_threshold)
        
        return jsonify({
            'results': retrieved_docs,
            'query': query,
            'total_results': len(retrieved_docs)
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
