# app/query_router.py - NEW FILE
"""
Smart query router that decides:
1. Does this need RAG at all? (e.g., "what is RAG?" → just LLM)
2. Should we use embeddings + LLM (hybrid)?
3. Should we use only LLM reasoning?
"""

from typing import Dict, Tuple
import re

class QueryRouter:
    """
    Routes queries to the appropriate processing pipeline
    """
    
    # Patterns that DON'T need RAG/embeddings
    NON_RAG_PATTERNS = [
        # General questions
        r'\bwhat is\b',
        r'\bwhat are\b',
        r'\bdefine\b',
        r'\bexplain\b',
        r'\bhow does\b.*\bwork\b',
        r'\btell me about\b',
        
        # Greetings
        r'^(hi|hello|hey|good morning|good afternoon)\b',
        
        # Simple facts
        r'\bwho is\b',
        r'\bwhen was\b',
        r'\bwhere is\b',
    ]
    
    # Keywords that indicate RAG architecture recommendation needed
    RAG_RECOMMENDATION_KEYWORDS = [
        'build', 'create', 'implement', 'design', 'need', 'want',
        'system', 'architecture', 'chatbot', 'assistant', 'search',
        'retrieval', 'documents', 'knowledge base', 'qa system',
        'recommendation', 'how to build', 'best way to', 'which rag'
    ]
    
    @staticmethod
    def route(query: str) -> Dict[str, any]:
        """
        Analyze query and decide routing strategy
        
        Returns:
        {
            'mode': 'llm_only' | 'hybrid' | 'embedding_heavy',
            'needs_rag': bool,
            'is_conversational': bool,
            'is_recommendation_query': bool,
            'confidence': float
        }
        """
        query_lower = query.lower().strip()
        
        # Empty or very short queries
        if len(query_lower) < 3:
            return {
                'mode': 'llm_only',
                'needs_rag': False,
                'is_conversational': True,
                'is_recommendation_query': False,
                'confidence': 0.9,
                'reason': 'Too short for RAG search'
            }
        
        # Check if it's a general question (no RAG needed)
        is_general_question = any(
            re.search(pattern, query_lower) 
            for pattern in QueryRouter.NON_RAG_PATTERNS
        )
        
        if is_general_question:
            return {
                'mode': 'llm_only',
                'needs_rag': False,
                'is_conversational': True,
                'is_recommendation_query': False,
                'confidence': 0.85,
                'reason': 'General question - no architecture search needed'
            }
        
        # Check if asking for RAG recommendation
        recommendation_score = sum(
            1 for kw in QueryRouter.RAG_RECOMMENDATION_KEYWORDS 
            if kw in query_lower
        )
        
        is_recommendation = recommendation_score >= 1
        
        if not is_recommendation:
            return {
                'mode': 'llm_only',
                'needs_rag': False,
                'is_conversational': True,
                'is_recommendation_query': False,
                'confidence': 0.75,
                'reason': 'Not requesting architecture recommendation'
            }
        
        # It's a recommendation query - decide hybrid strategy
        # Check if it has specific technical details
        has_technical_details = len(query.split()) > 15 or any(word in query_lower for word in [
            'image', 'video', 'memory', 'graph', 'multimodal', 
            'federated', 'accuracy', 'legal', 'medical'
        ])
        
        if has_technical_details:
            return {
                'mode': 'hybrid',
                'needs_rag': True,
                'is_conversational': False,
                'is_recommendation_query': True,
                'confidence': 0.9,
                'reason': 'Complex recommendation query - use full hybrid'
            }
        else:
            return {
                'mode': 'embedding_heavy',
                'needs_rag': True,
                'is_conversational': False,
                'is_recommendation_query': True,
                'confidence': 0.7,
                'reason': 'Simple recommendation - embedding + light LLM'
            }


def answer_with_llm_only(query: str) -> str:
    """
    Answer general questions using only LLM (no RAG needed)
    Uses FREE Hugging Face Inference API
    """
    from transformers import pipeline
    
    # Use free model - no API key needed for local inference
    try:
        # Try to use local model first
        generator = pipeline(
            'text2text-generation',
            model='google/flan-t5-base',
            device=-1  # CPU
        )
        
        prompt = f"Answer this question clearly and concisely: {query}"
        
        result = generator(
            prompt,
            max_length=200,
            num_return_sequences=1,
            temperature=0.7
        )
        
        return result[0]['generated_text']
    
    except Exception as e:
        # Fallback to simple responses
        query_lower = query.lower()
        
        if 'what is rag' in query_lower:
            return """RAG (Retrieval-Augmented Generation) is a technique that combines:
1. **Retrieval**: Finding relevant documents from a knowledge base
2. **Generation**: Using an LLM to generate answers based on retrieved context

It helps reduce hallucinations and provides more accurate, grounded responses."""
        
        elif 'how does rag work' in query_lower:
            return """RAG works in these steps:
1. User asks a question
2. System converts question to embeddings
3. Retrieves most similar documents from vector database
4. Passes retrieved context + question to LLM
5. LLM generates answer based on provided context"""
        
        else:
            return f"I understand you're asking about: '{query}'. For specific RAG architecture recommendations, please describe what system you want to build."