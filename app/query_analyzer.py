# app/query_analyzer.py
from typing import Dict, List

def analyze_query_features(problem: str) -> dict:
    """
    Improved feature detection:
    - stronger multimodal/image detection (vision, ocr, clip, blip, image, photo, screenshot, pdf)
    - preserves previous features and returns a richer complexity score
    """
    problem_lower = (problem or "").lower()

    # Expanded multimodal tokens (vision, VLMs, OCR, image formats)
    multimodal_tokens = [
        'image', 'images', 'visual', 'photo', 'picture', 'diagram', 'screenshot', 'ocr',
        'vision', 'vlm', 'clip', 'blip', 'blip2', 'image-caption', 'img', 'pdf', 'jpeg', 'png',
        'multimodal', 'visual-language', 'video', 'frame', 'camera', 'scene', 'object-detection'
    ]

    features = {
        'needs_memory': any(word in problem_lower for word in [
            'memory', 'remember', 'conversation', 'history', 'context', 'past', 'previous', 'recall',
            'conversational', 'dialogue', 'chat', 'personalized', 'preferences', 'long-term', 'session'
        ]),
        'needs_accuracy': any(word in problem_lower for word in [
            'accurate', 'accuracy', 'verify', 'verification', 'validation', 'compliance',
            'legal', 'medical', 'critical', 'high-stakes', 'precise', 'fact-check', 'reliable', 'trustworthy'
        ]),
        'needs_reasoning': any(word in problem_lower for word in [
            'reasoning', 'multi-step', 'complex', 'analysis', 'planning', 'autonomous', 'agent', 'tool',
            'workflow', 'orchestration', 'multi-hop', 'chain', 'deliberative'
        ]),
        'is_multimodal': any(tok in problem_lower for tok in multimodal_tokens),
        'needs_graph': any(word in problem_lower for word in [
            'graph', 'knowledge graph', 'entity', 'entities', 'relationship', 'connections', 'network', 'linked'
        ]),
        'is_simple': any(word in problem_lower for word in [
            'simple', 'basic', 'straightforward', 'faq', 'easy', 'quick', 'minimal', 'lightweight'
        ]),
        'word_count': len((problem or "").split()),
        'has_multiple_requirements': ((problem_lower.count(' and ') + problem_lower.count(' also ') + problem_lower.count(' with ')) >= 2)
    }

    # complexity_score: mix of reasoning needed, multiple reqs, and wordiness
    features['complexity_score'] = (
        (1.0 if features['needs_reasoning'] else 0.0) * 0.45 +
        (1.0 if features['has_multiple_requirements'] else 0.0) * 0.25 +
        (min(features['word_count'] / 60.0, 1.0)) * 0.30
    )

    return features


def boost_scores_by_features(scores: List[Dict], features: dict) -> List[Dict]:
    """
    Improved boosting:
    - much stronger boost for multimodal queries to ensure Multimodal RAG surfaces
    - memory, accuracy, reasoning boosts refined
    - careful penalties for mismatches
    """
    boosted = []

    # convert names to lowercase for matching convenience
    for item in scores:
        name_l = item['name'].lower()
        score = float(item.get('final_score', 0.0))

        # Multimodal boost: very strong (images/vision are explicit)
        if features.get('is_multimodal', False):
            if 'multimodal' in name_l or 'image' in name_l or 'vision' in name_l:
                score *= 1.6   # big boost for correct family
            elif 'agentic' in name_l:
                score *= 1.15  # agentic can still help if complex orchestration needed
            else:
                score *= 0.75  # demote non-vision solutions

        # Memory boost
        if features.get('needs_memory', False):
            if 'memory' in name_l or 'memory-augmented' in name_l or 'memory' in name_l:
                score *= 1.30

        # Accuracy boost
        if features.get('needs_accuracy', False):
            if 'self' in name_l or 'reranker' in name_l or 'graph' in name_l:
                score *= 1.20

        # Reasoning boost
        if features.get('needs_reasoning', False):
            if 'agentic' in name_l or 'adaptive' in name_l or 'graph' in name_l:
                score *= 1.25

        # Penalty for over-complex solutions to clearly simple problems
        if features.get('is_simple', False) and features.get('complexity_score', 0.0) < 0.3:
            if 'agentic' in name_l or 'graph' in name_l:
                score *= 0.85

        # avoid runaway scores: clamp to a reasonable range
        item['final_score'] = max(0.0, min(score, 10.0))  # allow >1 before re-normalize if needed
        boosted.append(item)

    # Re-sort by boosted scores
    boosted.sort(key=lambda x: x['final_score'], reverse=True)
    return boosted
