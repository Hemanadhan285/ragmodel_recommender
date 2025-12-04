"""
llm_reasoner.py

Improved LLM prompt & parsing:
- Enforces strict JSON with modality & feature flags
- Robust parsing and safe fallback
"""
import os
from typing import List, Dict, Any
from dotenv import load_dotenv
load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "google/flan-t5-small")
HF_API_KEY = os.getenv("HF_API_KEY", None)

# Local model lazy loader
_model = None
_tokenizer = None

def _ensure_local_model():
    global _model, _tokenizer
    if _model is None:
        if LLM_MODEL == "hf_api" and HF_API_KEY:
            # HF API path; no local model
            return None
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        _tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        _model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
    return _model

def _call_hf_api(prompt: str) -> str:
    """
    Minimal HF API call to text-generation or text-instruction endpoints for fallback.
    """
    import requests
    headers = {"Authorization": f"Bearer {HF_API_KEY}", "Content-Type": "application/json"}
    url = f"https://api-inference.huggingface.co/models/{LLM_MODEL}"
    resp = requests.post(url, headers=headers, json={"inputs": prompt, "options": {"wait_for_model": True}})
    resp.raise_for_status()
    out = resp.json()
    if isinstance(out, list) and "generated_text" in out[0]:
        return out[0]["generated_text"]
    elif isinstance(out, dict) and "error" in out:
        raise RuntimeError(out["error"])
    else:
        # try to pick first string
        if isinstance(out, list) and "generated_text" not in out[0]:
            return str(out[0])
        return str(out)

def _try_parse_json(raw: str) -> Any:
    """
    Attempt to extract and parse the first JSON object from raw text robustly.
    """
    import re, json
    # Try to find the first {...} block
    m = re.search(r"(\{[\s\S]*\})", raw)
    if not m:
        return None
    s = m.group(1)
    try:
        return json.loads(s)
    except Exception:
        # some LLMs use single quotes or trailing commas; try a few heuristics
        try:
            fixed = s.replace("'", '"')
            fixed = fixed.replace(",]", "]").replace(",}", "}")
            return json.loads(fixed)
        except Exception:
            # fallback: try to extract key parts manually (last resort)
            return None

def reason_against_candidates(problem: str, candidates: List[Dict[str, Any]], top_k: int = 5) -> Dict[str, Any]:
    """
    Run the LLM to score and explain candidate architectures.
    Returns dict with:
      - architecture_scores: [{name, score(0..1), reasoning}, ...]
      - improvements (map)
      - weaknesses (map)
      - recommended_ranking: [names...]
      - is_multimodal (bool)
      - has_memory_need (bool)
      - needs_reasoning (bool)
      - complexity_score (0..1)
    """
    # Build candidate summary
    candidate_texts = []
    for c in candidates[:top_k]:
        candidate_texts.append(
            f"NAME: {c.get('name')}\nDESC: {c.get('description', '')}\nMECH: {c.get('mechanism', '')}\nKW: {', '.join(c.get('keywords', [])[:8])}\n"
        )

    # Strong prompt that requires specific JSON fields and flags
    prompt = (
        "You are an expert systems architect. Evaluate candidate retrieval-augmented-generation (RAG) architectures "
        "against the user's problem statement. Immediately output STRICT JSON (no extra commentary) with these keys:\n\n"
        "1) architecture_scores: list of objects {name: string, score: number (0..1), reasoning: string}\n"
        "2) improvements: map from architecture name to list of suggested improvements (strings)\n"
        "3) weaknesses: map from architecture name to list of weaknesses (strings)\n"
        "4) recommended_ranking: list of architecture names sorted by score desc\n"
        "5) is_multimodal: boolean (true if the problem clearly mentions images/audio/video/ocr/multimodal)\n"
        "6) has_memory_need: boolean (true if the problem asks to remember conversations or state)\n"
        "7) needs_reasoning: boolean (true if multi-step or complex reasoning is required)\n"
        "8) complexity_score: number between 0 and 1 indicating problem complexity\n\n"
        f"Problem: {problem}\n\n"
        "Candidates:\n"
        + "\n---\n".join(candidate_texts)
        + "\n\nReturn the JSON now. Keep numbers between 0 and 1. Use plain JSON only."
    )

    # Generate
    raw = ""
    try:
        if LLM_MODEL == "hf_api" and HF_API_KEY:
            raw = _call_hf_api(prompt)
        else:
            _ensure_local_model()
            input_ids = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).input_ids
            gen = _model.generate(input_ids, max_new_tokens=512, do_sample=False, num_beams=2)
            raw = _tokenizer.decode(gen[0], skip_special_tokens=True)
    except Exception as e:
        # If LLM failed, fallback to simple heuristic
        raw = ""

    # Parse JSON
    payload = _try_parse_json(raw) if raw else None

    # If parse failed, produce a conservative fallback payload (derive basic flags heuristically)
    if payload is None:
        # Heuristic detection from problem text
        text = (problem or "").lower()
        is_multimodal = any(tok in text for tok in ["image", "ocr", "photo", "picture", "visual", "multimodal", "clip", "blip", "screenshot", "video"])
        has_memory = any(tok in text for tok in ["remember", "memory", "conversation", "history"])
        needs_reasoning = any(tok in text for tok in ["reasoning", "multi-step", "complex", "chain", "workflow", "agent"])
        complexity_score = 0.5 if needs_reasoning else min(1.0, max(0.1, len(text.split()) / 60.0))

        # Fallback uniform scoring: keep architecture scores neutral but boost obvious matches
        arch_scores = []
        improvements = {}
        weaknesses = {}
        for c in candidates[:top_k]:
            name = c.get("name")
            # choose a base score from presence of keywords
            score = 0.5
            lowname = (name or "").lower()
            if is_multimodal and ("multi" in lowname or "modal" in lowname or "image" in lowname or "vision" in lowname):
                score = 0.9
            if has_memory and "memory" in lowname:
                score = max(score, 0.85)
            if needs_reasoning and ("agentic" in lowname or "adaptive" in lowname or "graph" in lowname):
                score = max(score, 0.8)
            arch_scores.append({"name": name, "score": float(score), "reasoning": f"Fallback heuristic score for {name}."})
            improvements[name] = ["Tune retrieval", "Add reranker"]
            weaknesses[name] = ["Needs evaluation", "May be slow"]

        ranking = [x["name"] for x in sorted(arch_scores, key=lambda z: z["score"], reverse=True)]
        return {
            "architecture_scores": arch_scores,
            "improvements": improvements,
            "weaknesses": weaknesses,
            "recommended_ranking": ranking,
            "is_multimodal": is_multimodal,
            "has_memory_need": has_memory,
            "needs_reasoning": needs_reasoning,
            "complexity_score": float(complexity_score)
        }

    # Validate and normalize payload fields
    arch_scores = payload.get("architecture_scores", [])
    # Normalize scores to 0..1 and ensure reasoning present
    for item in arch_scores:
        try:
            item["score"] = max(0.0, min(1.0, float(item.get("score", 0.0))))
        except Exception:
            item["score"] = 0.5
        if "reasoning" not in item:
            item["reasoning"] = ""

    improvements = payload.get("improvements", {})
    weaknesses = payload.get("weaknesses", {})
    ranking = payload.get("recommended_ranking", [x["name"] for x in sorted(arch_scores, key=lambda z: z["score"], reverse=True)])

    # Extract flags with defaults
    is_multimodal = bool(payload.get("is_multimodal", False))
    has_memory_need = bool(payload.get("has_memory_need", False))
    needs_reasoning = bool(payload.get("needs_reasoning", False))
    try:
        complexity_score = float(payload.get("complexity_score", 0.0))
        complexity_score = max(0.0, min(1.0, complexity_score))
    except Exception:
        complexity_score = 0.0

    return {
        "architecture_scores": arch_scores,
        "improvements": improvements,
        "weaknesses": weaknesses,
        "recommended_ranking": ranking,
        "is_multimodal": is_multimodal,
        "has_memory_need": has_memory_need,
        "needs_reasoning": needs_reasoning,
        "complexity_score": complexity_score
    }
