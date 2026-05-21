from flask import Blueprint, request, jsonify
from src.utils.memory_file_handler import delete_file, clear_cache_folder
from src.utils.memory_storage import TypesenseVectorStore, CacheManager
from src.models.database import db, Document as DocModel, DocumentChunk
import os

delete_bp = Blueprint('delete', __name__)

@delete_bp.route('/delete-document', methods=['DELETE'])
def delete_document():
    try:
        data = request.get_json()
        
        if not data or 'document_id' not in data:
            return jsonify({'error': 'Document ID is required'}), 400
        
        document_id = data['document_id']
        
        # Find document in database
        doc = DocModel.query.get(document_id)
        if not doc:
            return jsonify({'error': 'Document not found'}), 404
        
        # Delete from Typesense
        vector_store = TypesenseVectorStore()
        vector_store.delete_by_document_id(document_id)
        
        # Delete file from cache
        delete_file(doc.file_path)
        
        # Delete from database (cascades to chunks)
        db.session.delete(doc)
        db.session.commit()
        
        # Clear related cache entries
        cache = CacheManager()
        cache.delete(f"doc_{document_id}")
        
        return jsonify({
            'message': 'Document deleted successfully',
            'document_id': document_id,
            'filename': doc.original_filename
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@delete_bp.route('/clear-all', methods=['DELETE'])
def clear_all():
    try:
        # Clear Typesense
        vector_store = TypesenseVectorStore()
        vector_store.clear_all()
        
        # Clear database
        DocumentChunk.query.delete()
        DocModel.query.delete()
        db.session.commit()
        
        # Clear cache folder
        clear_cache_folder()
        
        # Clear memory cache
        cache = CacheManager()
        cache.clear()
        
        return jsonify({
            'message': 'All data cleared successfully',
            'storage_type': 'memory-based'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@delete_bp.route('/clear-cache', methods=['DELETE'])
def clear_cache():
    try:
        cache = CacheManager()
        cache.clear()
        
        return jsonify({
            'message': 'Memory cache cleared successfully'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@delete_bp.route('/stats', methods=['GET'])
def get_stats():
    try:
        # Database stats
        total_docs = DocModel.query.count()
        total_chunks = DocumentChunk.query.count()
        
        # Cache stats
        cache = CacheManager()
        cache_size = len(cache.cache)
        
        return jsonify({
            'total_documents': total_docs,
            'total_chunks': total_chunks,
            'cache_entries': cache_size,
            'storage_type': 'memory-based'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500