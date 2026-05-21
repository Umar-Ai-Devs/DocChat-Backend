from flask import Blueprint, request, jsonify
from src.utils.file_handler import delete_file
from src.utils.embedding_util import VectorStore
import os

delete_bp = Blueprint('delete', __name__)

# Initialize vector store
vector_store = VectorStore()

@delete_bp.route('/document-status', methods=['GET'])
def document_status():
    try:
        count = vector_store.collection.count()
        return jsonify({'has_document': count > 0, 'chunk_count': count}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@delete_bp.route('/delete-file', methods=['DELETE'])
def delete_uploaded_file():
    try:
        data = request.get_json()
        
        if not data or 'filepath' not in data:
            return jsonify({'error': 'Filepath is required'}), 400
        
        filepath = data['filepath']
        
        # Delete file from filesystem
        success = delete_file(filepath)
        
        if success:
            return jsonify({
                'message': 'File deleted successfully',
                'filepath': filepath
            }), 200
        else:
            return jsonify({'error': 'File not found or could not be deleted'}), 404
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@delete_bp.route('/clear-embeddings', methods=['DELETE'])
def clear_all_embeddings():
    try:
        # Delete the collection and recreate it
        collection_name = vector_store.collection.name
        vector_store.client.delete_collection(name=collection_name)
        vector_store.collection = vector_store.client.create_collection(name=collection_name)
        
        return jsonify({
            'message': 'All embeddings cleared successfully'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@delete_bp.route('/delete-document', methods=['DELETE'])
def delete_document():
    try:
        data = request.get_json()
        
        if not data or 'document_id' not in data:
            return jsonify({'error': 'Document ID is required'}), 400
        
        document_id = data['document_id']
        
        # Delete specific document from vector store
        try:
            vector_store.collection.delete(ids=[document_id])
            return jsonify({
                'message': 'Document deleted successfully',
                'document_id': document_id
            }), 200
        except Exception:
            return jsonify({'error': 'Document not found'}), 404
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@delete_bp.route('/cleanup', methods=['DELETE'])
def cleanup_all():
    try:
        # Clear all embeddings
        collection_name = vector_store.collection.name
        vector_store.client.delete_collection(name=collection_name)
        vector_store.collection = vector_store.client.create_collection(name=collection_name)
        
        # Delete all uploaded files
        upload_folder = 'uploads'
        deleted_files = []
        
        if os.path.exists(upload_folder):
            for filename in os.listdir(upload_folder):
                filepath = os.path.join(upload_folder, filename)
                if os.path.isfile(filepath):
                    try:
                        os.remove(filepath)
                        deleted_files.append(filename)
                    except Exception:
                        pass
        
        return jsonify({
            'message': 'Cleanup completed successfully',
            'embeddings_cleared': True,
            'files_deleted': deleted_files,
            'total_files_deleted': len(deleted_files)
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500