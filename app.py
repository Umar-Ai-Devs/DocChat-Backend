from flask import Flask, jsonify
from flask_cors import CORS
from src.routes.upload import upload_bp
from src.routes.extract import extract_bp
from src.routes.embedding import embedding_bp
from src.routes.query import query_bp
from src.routes.delete import delete_bp
import os

def create_app():
    app = Flask(__name__)
    CORS(app)
    
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
    app.config['UPLOAD_FOLDER'] = 'uploads'
    
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    app.register_blueprint(upload_bp, url_prefix='/api')
    app.register_blueprint(extract_bp, url_prefix='/api')
    app.register_blueprint(embedding_bp, url_prefix='/api')
    app.register_blueprint(query_bp, url_prefix='/api')
    app.register_blueprint(delete_bp, url_prefix='/api')
    
    @app.route('/health')
    def health_check():
        return jsonify({'status': 'healthy', 'message': 'DocChat API is running'}), 200
    
    @app.route('/')
    def root():
        return jsonify({
            'message': 'DocChat API',
            'version': '1.0.0',
            'endpoints': {
                'upload': '/api/upload',
                'extract': '/api/extract',
                'generate_embeddings': '/api/generate-embeddings',
                'search': '/api/search',
                'query': '/api/query',
                'chat': '/api/chat',
                'delete_file': '/api/delete-file',
                'clear_embeddings': '/api/clear-embeddings',
                'cleanup': '/api/cleanup'
            }
        }), 200
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'error': 'Endpoint not found'}), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({'error': 'Internal server error'}), 500
    
    @app.errorhandler(413)
    def too_large(error):
        return jsonify({'error': 'File too large'}), 413
    
    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=5000)