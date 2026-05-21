from flask import Blueprint, request, jsonify
from src.utils.file_handler import save_file, delete_file
from src.utils.text_extractor import extract_text_from_file
from src.utils.embedding_util import process_and_store_document, VectorStore
from langchain_core.documents import Document
import os

upload_bp = Blueprint('upload', __name__)

@upload_bp.route('/upload', methods=['POST'])
def upload_file():
    filepath = None
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Delete any previously uploaded files
        upload_folder = 'uploads'
        if os.path.exists(upload_folder):
            for old_file in os.listdir(upload_folder):
                old_path = os.path.join(upload_folder, old_file)
                if os.path.isfile(old_path):
                    os.remove(old_path)

        # Save file
        filepath = save_file(file)
        if not filepath:
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Extract text
        text_content = extract_text_from_file(filepath)
        if not text_content:
            # Cleanup garbage file if text extraction fails
            delete_file(filepath)
            return jsonify({'error': 'Could not extract text from file'}), 400
        
        # Create document
        document = Document(
            page_content=text_content,
            metadata={
                'source': filepath,
                'filename': file.filename,
                'file_type': filepath.split('.')[-1].lower()
            }
        )
        
        # Clear old embeddings before storing new document
        vector_store = VectorStore()
        collection_name = vector_store.collection.name
        vector_store.client.delete_collection(name=collection_name)
        vector_store.collection = vector_store.client.create_collection(name=collection_name)
        VectorStore._instance = None

        # Process and store (split, embed, store)
        chunks_created, _ = process_and_store_document(document)
        
        return jsonify({
            'message': 'File uploaded and processed successfully',
            'filename': file.filename,
            'chunks_created': chunks_created,
            'filepath': filepath
        }), 200
        
    except Exception as e:
        # Cleanup garbage file on any error
        if filepath:
            delete_file(filepath)
        print(f"Upload error: {str(e)}")
        return jsonify({'error': str(e)}), 500
