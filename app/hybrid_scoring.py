"""
hybrid_scoring.py

Implements normalization and weighted fusion:
FinalScore = w_embed * EmbScore + w_llm * LLMScore

Provides utilities to normalize lists and compute final ranking.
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

def hybrid_fusion(embed_items: List[Dict[str, Any]], llm_items: List[Dict[str, Any]], w_embed: float = 0.5, w_llm: float = 0.5) -> List[Dict[str, Any]]:
    """
    embed_items: [{name, score, ...}]
    llm_items: [{name, score, ...}]
    Returns sorted list of {name, final_score, embed_score, llm_score, reasoning (if present)}
    """
    # build maps
    embed_map = {x["name"]: float(x["score"]) for x in embed_items}
    llm_map = {x["name"]: float(x["score"]) for x in llm_items}

    # normalize
    embed_norm_vals = normalize_scores(list(embed_map.values()))
    llm_norm_vals = normalize_scores(list(llm_map.values()))
    # assign normalized back by order of keys
    embed_keys = list(embed_map.keys())
    llm_keys = list(llm_map.keys())

    embed_norm_map = {}
    for k, v in zip(embed_keys, embed_norm_vals):
        embed_norm_map[k] = v
    llm_norm_map = {}
    for k, v in zip(llm_keys, llm_norm_vals):
        llm_norm_map[k] = v

    # union of names
    names = set(list(embed_map.keys()) + list(llm_map.keys()))
    results = []
    for name in names:
        e = embed_norm_map.get(name, 0.0)
        l = llm_norm_map.get(name, 0.0)
        final = w_embed * e + w_llm * l
        reasoning = None
        # find reasoning from llm_items (if present)
        for it in llm_items:
            if it["name"] == name and "reasoning" in it:
                reasoning = it.get("reasoning")
                break
        results.append({"name": name, "final_score": float(final), "embed_score": float(e), "llm_score": float(l), "reasoning": reasoning})
    # sort desc
    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results
