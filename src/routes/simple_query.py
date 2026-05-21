from flask import Blueprint, request, jsonify
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from src.utils.simple_storage import SimpleRAGRetriever

load_dotenv()

simple_query_bp = Blueprint('simple_query', __name__)

llm = None
prompt_template = None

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
            template="""Answer the question based on the provided context.

Context:
{context}

Question: {question}

Answer:"""
        )
    
    return llm, prompt_template

def simple_rag(query: str, top_k=5) -> str:
    try:
        rag_retriever = SimpleRAGRetriever(top_k=15)
        llm_instance, prompt_tmpl = get_llm_components()
        
        retrieved_docs = rag_retriever.retrieve(query, score_threshold=-1.0)
        
        if not retrieved_docs:
            return "No relevant documents found."

        # Count documents by filename
        doc_counts = {}
        for doc in retrieved_docs:
            filename = doc['metadata'].get('filename', 'Unknown')
            doc_counts[filename] = doc_counts.get(filename, 0) + 1
        
        # Find most frequent document
        most_frequent_doc = max(doc_counts.items(), key=lambda x: x[1])[0]
        
        # For general queries, use only most frequent document
        general_queries = ['what is this document', 'describe this document', 'what document is this']
        is_general_query = any(phrase in query.lower() for phrase in general_queries)
        
        if is_general_query:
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
            context_parts.append(f"Document: {filename}\\n{doc['content']}")
        
        context = "\\n\\n".join(context_parts)
        
        if not context.strip():
            return "No relevant documents found."

        chain = prompt_tmpl | llm_instance | StrOutputParser()
        
        response = chain.invoke({
            "context": context,
            "question": query
        })
        
        return response
        
    except Exception as e:
        print(f"Simple RAG error: {str(e)}")
        raise

@simple_query_bp.route('/query', methods=['POST'])
def query_documents():
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({'error': 'Question is required'}), 400
        
        question = data['question']
        top_k = data.get('top_k', 5)
        
        # Get RAG response
        answer = simple_rag(question, top_k)
        
        # Get source documents for display
        rag_retriever = SimpleRAGRetriever(top_k=10)
        retrieved_docs = rag_retriever.retrieve(question, score_threshold=-1.0)
        
        return jsonify({
            'answer': answer,
            'question': question,
            'sources': retrieved_docs[:top_k],
            'total_sources': len(retrieved_docs),
            'storage_type': 'simple-cache'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500