from flask import Blueprint, request, jsonify
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from src.utils.embedding_util import EmbeddingManager, VectorStore, RAGRetriever

load_dotenv()

query_bp = Blueprint('query', __name__)

# Global variables for LLM components
llm = None
prompt_template = None

def get_llm_components():
    global llm, prompt_template

    if llm is None:
        groq_api_key = os.getenv("GROQ_API_KEY")

        llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.1-8b-instant",
            temperature=0.3,
            max_tokens=1000,
        )

    if prompt_template is None:
        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are an AI assistant.

Answer ONLY using the provided context.
If the answer is not found in the context, say:
"I could not find this information in the documents."

Context:
{context}

Question:
{question}

Answer:
"""
        )

    return llm, prompt_template

def is_vector_store_empty() -> bool:
    try:
        vector_store = VectorStore()
        return vector_store.collection.count() == 0
    except Exception:
        return True

def rag_simple(query: str, top_k=5) -> str:
    try:
        llm_instance, prompt_tmpl = get_llm_components()

        # If no document uploaded, answer directly like ChatGPT
        if is_vector_store_empty():
            print("Vector store empty - using plain LLM")
            return llm_instance.invoke(query).content

        embedding_manager = EmbeddingManager()
        vector_store = VectorStore()
        rag_retriever = RAGRetriever(vector_store, embedding_manager, top_k=top_k)

        print(f"Starting RAG retrieval for query: {query}")
        retrieved_docs = rag_retriever.retrieve(query, score_threshold=-1.0)
        print(f"Retrieved {len(retrieved_docs)} documents")

        if not retrieved_docs:
            return llm_instance.invoke(query).content

        # Build context from retrieved chunks (all from the single uploaded doc)
        context = "\n\n".join(
            f"Document: {doc['metadata'].get('filename', 'Unknown')}\n{doc['content']}"
            for doc in retrieved_docs[:top_k]
        )

        print("Invoking LLM chain...")
        chain = prompt_tmpl | llm_instance | StrOutputParser()
        return chain.invoke({"context": context, "question": query})

    except Exception as e:
        print(f"RAG simple error: {str(e)}")
        raise

@query_bp.route('/test', methods=['GET'])
def test_endpoint():
    return jsonify({'status': 'Query blueprint is working'}), 200

@query_bp.route('/query', methods=['POST'])
def query_documents():
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({'error': 'Question is required'}), 400
        
        question = data['question']
        top_k = data.get('top_k', 3)
        
        answer = rag_simple(question, top_k)
        
        return jsonify({
            'answer': answer,
            'question': question,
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
            'used_context': use_context
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
