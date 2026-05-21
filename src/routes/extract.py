from flask import Blueprint, request, jsonify
from src.utils.text_extractor import extract_text_from_file
import os

extract_bp = Blueprint('extract', __name__)

@extract_bp.route('/extract', methods=['POST'])
def extract_text_from_file():
    try:
        data = request.get_json()
        
        if not data or 'filepath' not in data:
            return jsonify({'error': 'Filepath is required'}), 400
        
        filepath = data['filepath']
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        # Extract text
        text_content = extract_text_from_file(filepath)
        
        if not text_content:
            return jsonify({'error': 'Could not extract text from file'}), 400
        
        return jsonify({
            'text': text_content,
            'length': len(text_content),
            'filepath': filepath
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500