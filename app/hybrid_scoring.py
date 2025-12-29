# app/hybrid_scoring.py (IMPROVED VERSION)
"""
Adaptive hybrid scoring that adjusts weights based on query characteristics
"""

from typing import List, Dict, Any
import math

def normalize_scores(scores: List[float]) -> List[float]:
    """
    Min-max normalize to 0..1. If all same, return 0.5 for each.
    """
    if not scores:
        return []
    mn = min(scores)
    mx = max(scores)
    if math.isclose(mx, mn):
        return [0.5 for _ in scores]
    return [(s - mn) / (mx - mn) for s in scores]

def calculate_adaptive_weights(
    features: Dict[str, Any],
    default_w_embed: float = 0.5,
    default_w_llm: float = 0.5
) -> tuple:
    """
    Calculate adaptive weights based on query features
    
    Logic:
    - High intent confidence → Trust LLM more
    - Multimodal queries → Trust embeddings less (keyword matching better)
    - Complex reasoning → Trust LLM more
    - Simple queries → Trust embeddings more
    """
    w_embed = default_w_embed
    w_llm = default_w_llm
    
    intent_confidence = features.get('intent_confidence', 0.5)
    complexity = features.get('complexity_score', 0.5)
    
    # High confidence in intent → Trust LLM more
    if intent_confidence > 0.7:
        w_llm = 0.65
        w_embed = 0.35
    
    # Multimodal queries → Adjust based on detection strength
    if features.get('is_multimodal', False):
        multimodal_strength = features.get('multimodal_strength', 1.0)
        if multimodal_strength > 0.7:
            # Strong multimodal signal → Trust LLM reasoning more
            w_llm = 0.7
            w_embed = 0.3
    
    # Complex reasoning → Trust LLM
    if features.get('needs_reasoning', False) and complexity > 0.6:
        w_llm = 0.7
        w_embed = 0.3
    
    # Simple queries → Trust embeddings
    if features.get('is_simple', False) and complexity < 0.3:
        w_embed = 0.7
        w_llm = 0.3
    
    # Memory needs → Balanced approach
    if features.get('needs_memory', False):
        w_embed = 0.5
        w_llm = 0.5
    
    # Normalize to sum to 1
    total = w_embed + w_llm
    w_embed = w_embed / total
    w_llm = w_llm / total
    
    return w_embed, w_llm

def hybrid_fusion(
    embed_items: List[Dict[str, Any]], 
    llm_items: List[Dict[str, Any]], 
    w_embed: float = 0.5, 
    w_llm: float = 0.5,
    features: Dict[str, Any] = None
) -> List[Dict[str, Any]]:
    """
    Enhanced hybrid fusion with adaptive weighting
    
    Args:
        embed_items: [{name, score, ...}] from semantic search
        llm_items: [{name, score, ...}] from LLM reasoning
        w_embed: Base embedding weight
        w_llm: Base LLM weight
        features: Query features for adaptive weighting
    """
    # Use adaptive weights if features provided
    if features:
        w_embed, w_llm = calculate_adaptive_weights(features, w_embed, w_llm)
        print(f"Adaptive weights: Embedding={w_embed:.2f}, LLM={w_llm:.2f}")
    
    # Build score maps
    embed_map = {x["name"]: float(x["score"]) for x in embed_items}
    llm_map = {x["name"]: float(x["score"]) for x in llm_items}
    
    # Normalize scores
    embed_norm_vals = normalize_scores(list(embed_map.values()))
    llm_norm_vals = normalize_scores(list(llm_map.values()))
    
    # Create normalized maps
    embed_norm_map = dict(zip(embed_map.keys(), embed_norm_vals))
    llm_norm_map = dict(zip(llm_map.keys(), llm_norm_vals))
    
    # Union of all architecture names
    all_names = set(list(embed_map.keys()) + list(llm_map.keys()))
    
    results = []
    for name in all_names:
        e_norm = embed_norm_map.get(name, 0.0)
        l_norm = llm_norm_map.get(name, 0.0)
        
        # Calculate final score with adaptive weights
        final = w_embed * e_norm + w_llm * l_norm
        
        # Find reasoning from LLM items
        reasoning = None
        for item in llm_items:
            if item["name"] == name and "reasoning" in item:
                reasoning = item.get("reasoning")
                break
        
        results.append({
            "name": name,
            "final_score": float(final),
            "embed_score": float(e_norm),
            "llm_score": float(l_norm),
            "reasoning": reasoning,
            "weights_used": {"embed": w_embed, "llm": w_llm}
        })
    
    # Sort by final score (descending)
    results.sort(key=lambda x: x["final_score"], reverse=True)
    
    return results

def apply_confidence_boost(
    results: List[Dict[str, Any]], 
    features: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Apply additional confidence boost to top result if it's a strong match
    """
    if not results:
        return results
    
    top_result = results[0]
    second_score = results[1]["final_score"] if len(results) > 1 else 0.0
    
    # If top result is significantly better AND matches intent strongly
    score_gap = top_result["final_score"] - second_score
    
    if score_gap > 0.3:  # Strong gap
        intent_confidence = features.get('intent_confidence', 0.5)
        if intent_confidence > 0.7:
            # Boost top result even more
            top_result["final_score"] *= 1.1
            top_result["final_score"] = min(top_result["final_score"], 1.0)
    
    return results