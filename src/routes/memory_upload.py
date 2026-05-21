from flask import Blueprint, request, jsonify
from src.utils.memory_file_handler import save_file, get_file_size
from src.utils.text_extractor import extract_text_from_file_from_file
from src.utils.memory_storage import process_and_store_document
from src.models.database import db, Document as DocModel
from langchain_core.documents import Document
import os

upload_bp = Blueprint('upload', __name__)

@upload_bp.route('/upload', methods=['POST'])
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
        
        # Get file info
        file_size = get_file_size(filepath)
        file_type = file.filename.rsplit('.', 1)[1].lower()
        
        # Create database record
        doc_model = DocModel(
            filename=os.path.basename(filepath),
            original_filename=file.filename,
            file_path=filepath,
            file_size=file_size,
            file_type=file_type
        )
        db.session.add(doc_model)
        db.session.flush()  # Get ID
        
        # Extract text
        text_content = extract_text_from_file(filepath)
        if not text_content:
            db.session.rollback()
            return jsonify({'error': 'Could not extract text from file'}), 400
        
        # Create document for processing
        document = Document(
            page_content=text_content,
            metadata={
                'filename': file.filename,
                'file_type': file_type,
                'source': filepath,
                'document_id': doc_model.id
            }
        )
        
        # Process and store
        chunks_created, embedding_dim = process_and_store_document(document, doc_model)
        
        return jsonify({
            'message': 'File uploaded and processed successfully',
            'document_id': doc_model.id,
            'filename': file.filename,
            'file_size': file_size,
            'chunks_created': chunks_created,
            'embedding_dimension': embedding_dim,
            'storage': 'memory-based'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500