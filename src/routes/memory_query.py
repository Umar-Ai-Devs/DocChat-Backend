from flask import Blueprint, request, jsonify
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from src.utils.memory_storage import MemoryRAGRetriever, CacheManager
from src.models.database import db, Document as DocModel

load_dotenv()

query_bp = Blueprint('query', __name__)

# Global variables for LLM components
llm = None
prompt_template = None
cache = CacheManager()

def get_llm_components():
    global llm, prompt_template
    
    if llm is None:
        canopy_key = os.getenv("CANOPY_API_KEY")
        llm = ChatOpenAI(
            base_url="https://inference.canopywave.io/v1",
            api_key=canopy_key,
            model_name="moonshotai/kimi-k2-thinking",
            temperature=0.7,
            max_tokens=1000,
        )
    
    if prompt_template is None:
        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are an AI assistant. Answer the question based on the provided document context.

Context:
{context}

Question: {question}

Answer:
"""
        )
    
    return llm, prompt_template

def rag_simple(query: str, top_k=5) -> str:
    try:
        # Check cache first
        cache_key = f"rag_response_{hash(query)}_{top_k}"
        cached_response = cache.get(cache_key)
        if cached_response:
            return cached_response
        
        rag_retriever = MemoryRAGRetriever(top_k=15)
        llm_instance, prompt_tmpl = get_llm_components()
        
        print(f"Starting memory RAG retrieval for query: {query}")
        retrieved_docs = rag_retriever.retrieve(query, score_threshold=-1.0)
        print(f"Retrieved {len(retrieved_docs)} documents from memory")

        if not retrieved_docs:
            return "No relevant documents found."

        # Count documents by filename for prioritization
        doc_counts = {}
        for doc in retrieved_docs:
            filename = doc['metadata'].get('filename', 'Unknown')
            doc_counts[filename] = doc_counts.get(filename, 0) + 1
        
        # Find most frequent document
        most_frequent_doc = max(doc_counts.items(), key=lambda x: x[1])[0]
        print(f"Most frequent document: {most_frequent_doc} ({doc_counts[most_frequent_doc]} chunks)")
        
        # For general queries, prioritize most frequent document
        general_queries = ['what is this document', 'describe this document', 'what document is this', 'tell me about this document']
        is_general_query = any(phrase in query.lower() for phrase in general_queries)
        
        if is_general_query:
            print("General query detected - prioritizing most frequent document")
            filtered_docs = [doc for doc in retrieved_docs if doc['metadata'].get('filename') == most_frequent_doc]
            selected_docs = filtered_docs[:top_k]
        else:
            prioritized_docs = [doc for doc in retrieved_docs if doc['metadata'].get('filename') == most_frequent_doc]
            other_docs = [doc for doc in retrieved_docs if doc['metadata'].get('filename') != most_frequent_doc]
            selected_docs = prioritized_docs[:3] + other_docs[:2]
        
        # Build context
        context_parts = []
        for doc in selected_docs:
            filename = doc['metadata'].get('filename', 'Unknown')
            context_parts.append(f"Document: {filename}\n{doc['content']}")
        
        context = "\n\n".join(context_parts)
        
        if not context.strip():
            return "No relevant documents found."

        print("Invoking LLM chain...")
        chain = prompt_tmpl | llm_instance | StrOutputParser()
        
        response = chain.invoke({
            "context": context,
            "question": query
        })
        
        # Cache response
        cache.set(cache_key, response, expire=600)  # 10 minutes
        return response
        
    except Exception as e:
        print(f"Memory RAG error: {str(e)}")
        raise

@query_bp.route('/query', methods=['POST'])
def query_documents():
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({'error': 'Question is required'}), 400
        
        question = data['question']
        top_k = data.get('top_k', 5)
        
        # Get RAG response
        answer = rag_simple(question, top_k)
        
        # Get source documents for display
        rag_retriever = MemoryRAGRetriever(top_k=10)
        retrieved_docs = rag_retriever.retrieve(question, score_threshold=-1.0)
        
        return jsonify({
            'answer': answer,
            'question': question,
            'sources': retrieved_docs[:top_k],
            'total_sources': len(retrieved_docs),
            'storage_type': 'memory-based'
        }), 200
        
    except Exception as e:
        print(f"Query endpoint error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@query_bp.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        
        if not data or 'message' not in data:
            return jsonify({'error': 'Message is required'}), 400
        
        message = data['message']
        use_context = data.get('use_context', True)
        
        if use_context:
            response = rag_simple(message)
        else:
            llm_instance, _ = get_llm_components()
            response = llm_instance.invoke(message).content
        
        return jsonify({
            'response': response,
            'message': message,
            'used_context': use_context,
            'storage_type': 'memory-based'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@query_bp.route('/documents', methods=['GET'])
def list_documents():
    try:
        documents = DocModel.query.all()
        doc_list = []
        
        for doc in documents:
            doc_list.append({
                'id': doc.id,
                'filename': doc.original_filename,
                'file_size': doc.file_size,
                'file_type': doc.file_type,
                'upload_time': doc.upload_time.isoformat(),
                'chunks_created': doc.chunks_created
            })
        
        return jsonify({
            'documents': doc_list,
            'total_documents': len(doc_list),
            'storage_type': 'memory-based'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500