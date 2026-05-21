# DocChat Backend

A Flask-based backend for document chat application with RAG (Retrieval Augmented Generation) capabilities.

## Features

- **File Upload**: Support for PDF, DOCX, and TXT files
- **Text Extraction**: Extract text from uploaded documents
- **Embeddings**: Generate and store document embeddings using Sentence Transformers
- **Vector Search**: Semantic search through document chunks
- **AI Chat**: Query documents using AI with context-aware responses
- **Document Management**: Delete files and clear embeddings

## Setup

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Environment Variables**
Copy `.env` file and update with your API keys if needed.

3. **Run the Application**
```bash
python app.py
```

The server will start on `http://localhost:5000`

## API Endpoints

### File Operations
- `POST /api/upload` - Upload and process documents
- `POST /api/extract` - Extract text from file
- `DELETE /api/delete-file` - Delete uploaded file

### Embeddings
- `POST /api/generate-embeddings` - Generate embeddings for text
- `POST /api/search` - Search through embeddings
- `DELETE /api/clear-embeddings` - Clear all embeddings

### AI Chat
- `POST /api/query` - Query documents with AI
- `POST /api/chat` - Chat with or without document context

### Utility
- `GET /health` - Health check
- `DELETE /api/cleanup` - Clean up all files and embeddings

## Usage Examples

### Upload a Document
```bash
curl -X POST -F "file=@document.pdf" http://localhost:5000/api/upload
```

### Query Documents
```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?"}' \
  http://localhost:5000/api/query
```

### Chat
```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"message": "Explain the key concepts", "use_context": true}' \
  http://localhost:5000/api/chat
```

## Architecture

- **Flask**: Web framework
- **LangChain**: Document processing and AI integration
- **ChromaDB**: Vector database for embeddings
- **Sentence Transformers**: Embedding generation
- **OpenAI Compatible API**: AI responses via Canopy Wave

## File Structure

```
Backend/
├── src/
│   ├── routes/
│   │   ├── upload.py      # File upload handling
│   │   ├── extract.py     # Text extraction
│   │   ├── embedding.py   # Embedding operations
│   │   ├── query.py       # AI querying
│   │   └── delete.py      # File/data deletion
│   └── utils/
│       ├── file_handler.py    # File operations
│       ├── text_extractor.py  # Text extraction utilities
│       └── embedding_util.py  # Embedding management
├── app.py                 # Main Flask application
├── requirements.txt       # Dependencies
└── .env                  # Environment variables
```