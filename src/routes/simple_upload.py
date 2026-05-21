from flask import Blueprint, request, jsonify
from src.utils.memory_file_handler import save_file, get_file_size
from src.utils.text_extractor import extract_text_from_file
from src.utils.simple_storage import simple_process_and_store_document
from langchain_core.documents import Document
import os

simple_upload_bp = Blueprint('simple_upload', __name__)

@simple_upload_bp.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save file to cache
        filepath = save_file(file)
        if not filepath:
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Extract text
        text_content = extract_text_from_file(filepath)
        if not text_content:
            return jsonify({'error': 'Could not extract text from file'}), 400
        
        # Create document for processing
        document = Document(
            page_content=text_content,
            metadata={
                'filename': file.filename,
                'file_type': file.filename.rsplit('.', 1)[1].lower(),
                'source': filepath
            }
        )
        
        # Process and store
        chunks_created, embedding_dim = simple_process_and_store_document(document)
        
        return jsonify({
            'message': 'File uploaded and processed successfully',
            'filename': file.filename,
            'file_size': get_file_size(filepath),
            'chunks_created': chunks_created,
            'embedding_dimension': embedding_dim,
            'storage': 'simple-cache'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500