from sentence_transformers import SentenceTransformer
import numpy as np

_model = None

def get_model():
    """Get cached embedding model"""
    global _model
    if _model is None:
        print("Loading embedding model...")
        _model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    return _model

def encode(texts, batch_size=32):
    """
    Encode texts to embeddings (SEMANTIC, NOT KEYWORDS!)
    
    Example:
    "chatbot with memory" → [0.123, -0.456, 0.789, ...]
    "conversational AI" → [0.120, -0.450, 0.785, ...]  # Similar vectors!
    "image processing" → [0.890, -0.123, 0.234, ...]   # Different vectors!
    """
    model = get_model()
    embeddings = model.encode(texts, batch_size=batch_size, 
                             show_progress_bar=False, convert_to_numpy=True)
    return [list(map(float, e)) for e in np.asarray(embeddings)]

def encode_single(text):
    """Encode single text"""
    return encode([text])[0]


# ============================================================================
# FILE 2: llm_reasoner.py (IMPROVED - Better Model)
# ============================================================================

import os
import re
import json
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# USE PHI-3 (Much better than FLAN-T5!)
LLM_MODEL = os.getenv("LLM_MODEL", "microsoft/Phi-3-mini-4k-instruct")

_model = None
_tokenizer = None

def get_llm():
    """Load LLM (cached)"""
    global _model, _tokenizer
    if _model is None:
        print(f"Loading LLM: {LLM_MODEL}...")
        _tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=True)
        _model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
    return _model, _tokenizer

def reason_against_candidates(problem: str, candidates: List[Dict], top_k: int = 5):
    """
    IMPROVED: Use Phi-3 for better reasoning
    
    Returns: {
        "architecture_scores": [{"name": ..., "score": 0-1, "reasoning": ...}],
        "recommended_ranking": [names sorted by score]
    }
    """
    model, tokenizer = get_llm()
    
    # Build prompt
    candidate_text = ""
    for i, c in enumerate(candidates[:top_k], 1):
        candidate_text += f"\n{i}. {c['name']}\n"
        candidate_text += f"   Description: {c.get('description', '')[:200]}...\n"
        candidate_text += f"   Keywords: {', '.join(c.get('keywords', [])[:5])}\n"
    
    prompt = f"""<|system|>You are an expert in RAG architectures. Analyze which architecture best fits the user's problem.<|end|>
<|user|>
Problem: {problem}

Candidate Architectures:
{candidate_text}

For each architecture, provide:
1. Score (0-100): How well it matches
2. Reasoning: Why (2-3 sentences)

Format:
Architecture: [Name]
Score: [0-100]
Reasoning: [explanation]

Analyze all {len(candidates[:top_k])} candidates.<|end|>
<|assistant|>"""
    
    # Generate
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=800,
            temperature=0.7,
            do_sample=True,
            top_p=0.9
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Parse scores
    scores = []
    for candidate in candidates[:top_k]:
        name = candidate['name']
        
        # Extract score for this architecture
        pattern = rf"{re.escape(name)}[\s\S]*?Score:\s*(\d+)"
        match = re.search(pattern, response, re.IGNORECASE)
        
        if match:
            score = int(match.group(1))
            score = max(0, min(100, score)) / 100.0
        else:
            score = 0.5  # Default
        
        # Extract reasoning
        reasoning_pattern = rf"{re.escape(name)}[\s\S]*?Reasoning:\s*([^\n]+(?:\n(?!Architecture:)[^\n]+)*)"
        reasoning_match = re.search(reasoning_pattern, response, re.IGNORECASE)
        reasoning = reasoning_match.group(1).strip()[:300] if reasoning_match else f"LLM scored {score*100:.0f}/100"
        
        scores.append({
            "name": name,
            "score": score,
            "reasoning": reasoning
        })
    
    # Sort by score
    scores.sort(key=lambda x: x['score'], reverse=True)
    
    return {
        "architecture_scores": scores,
        "recommended_ranking": [s['name'] for s in scores]
    }
