from typing import Dict, List, Tuple
import re

class QueryIntent:
    """Detect the PRIMARY intent of the query"""
    
    INTENTS = {
        'multimodal': {
            'keywords': ['image', 'images', 'visual', 'photo', 'picture', 'diagram', 
                        'screenshot', 'ocr', 'vision', 'vlm', 'clip', 'blip', 'pdf scan',
                        'video', 'frame', 'camera', 'chart', 'graph visualization'],
            'weight': 2.0,
            'exclusivity': 0.9  # High exclusivity - if detected, strongly favor multimodal
        },
        'memory': {
            'keywords': ['memory', 'remember', 'conversation history', 'past interactions',
                        'personalized', 'user preferences', 'recall previous', 'context retention',
                        'long-term memory', 'session continuity'],
            'weight': 1.5,
            'exclusivity': 0.7
        },
        'accuracy_critical': {
            'keywords': ['accurate', 'accuracy', 'verify', 'validation', 'compliance',
                        'legal', 'medical', 'critical', 'high-stakes', 'fact-check',
                        'hallucination prevention', 'self-correct', 'reliable'],
            'weight': 1.5,
            'exclusivity': 0.6
        },
        'complex_reasoning': {
            'keywords': ['reasoning', 'multi-step', 'complex analysis', 'planning',
                        'autonomous', 'agent', 'orchestration', 'multi-hop',
                        'chain of thought', 'deliberative', 'workflow automation'],
            'weight': 1.5,
            'exclusivity': 0.7
        },
        'graph_structured': {
            'keywords': ['graph', 'knowledge graph', 'entity', 'relationship',
                        'connections', 'network', 'linked data', 'ontology',
                        'triple', 'semantic web'],
            'weight': 1.4,
            'exclusivity': 0.8
        },
        'distributed': {
            'keywords': ['federated', 'distributed', 'multiple sources', 'data silos',
                        'privacy-preserving', 'decentralized', 'multi-organization',
                        'cross-database', 'remote data'],
            'weight': 1.6,
            'exclusivity': 0.85
        },
        'iterative': {
            'keywords': ['iterative', 'multiple rounds', 'refinement', 'multi-phase',
                        'recursive', 'step-by-step retrieval', 'progressive search'],
            'weight': 1.3,
            'exclusivity': 0.6
        },
        'domain_specific': {
            'keywords': ['finance', 'legal', 'medical', 'healthcare', 'law', 'clinical',
                        'industry-specific', 'domain knowledge', 'specialized'],
            'weight': 1.2,
            'exclusivity': 0.5
        },
        'simple': {
            'keywords': ['simple', 'basic', 'straightforward', 'faq', 'quick',
                        'minimal', 'lightweight', 'easy to implement'],
            'weight': 0.8,
            'exclusivity': 0.4
        }
    }
    
    @staticmethod
    def detect_primary_intent(problem: str) -> Tuple[str, float]:
        """
        Detect the PRIMARY intent with confidence score.
        Returns: (intent_name, confidence_score)
        """
        problem_lower = problem.lower()
        
        # Score each intent
        intent_scores = {}
        for intent_name, config in QueryIntent.INTENTS.items():
            score = 0
            matches = 0
            for keyword in config['keywords']:
                if keyword in problem_lower:
                    score += 1
                    matches += 1
            
            if matches > 0:
                # Normalize by keyword count and apply weight
                normalized_score = (score / len(config['keywords'])) * config['weight']
                intent_scores[intent_name] = {
                    'score': normalized_score,
                    'exclusivity': config['exclusivity'],
                    'matches': matches
                }
        
        if not intent_scores:
            return 'simple', 0.5
        
        # Find intent with highest score
        primary_intent = max(intent_scores.items(), 
                           key=lambda x: x[1]['score'] * x[1]['exclusivity'])
        
        return primary_intent[0], primary_intent[1]['score']


def analyze_query_features(problem: str) -> dict:
    """
    Enhanced feature detection with intent-based analysis
    """
    problem_lower = (problem or "").lower()
    
    # Detect primary intent
    primary_intent, intent_confidence = QueryIntent.detect_primary_intent(problem)
    
    # Expanded detection tokens
    multimodal_tokens = [
        'image', 'images', 'visual', 'photo', 'picture', 'diagram', 'screenshot', 'ocr',
        'vision', 'vlm', 'clip', 'blip', 'blip2', 'image-caption', 'img', 'pdf', 'jpeg', 'png',
        'multimodal', 'visual-language', 'video', 'frame', 'camera', 'scene', 'object-detection',
        'chart', 'infographic', 'visualization'
    ]
    
    # Count intent indicators
    multimodal_count = sum(1 for tok in multimodal_tokens if tok in problem_lower)
    
    features = {
        # Primary intent detection
        'primary_intent': primary_intent,
        'intent_confidence': intent_confidence,
        
        # Feature flags
        'needs_memory': any(word in problem_lower for word in [
            'memory', 'remember', 'conversation', 'history', 'context', 'past', 'previous', 
            'recall', 'conversational', 'dialogue', 'chat', 'personalized', 'preferences', 
            'long-term', 'session', 'continuity', 'retain context'
        ]),
        
        'needs_accuracy': any(word in problem_lower for word in [
            'accurate', 'accuracy', 'verify', 'verification', 'validation', 'compliance',
            'legal', 'medical', 'critical', 'high-stakes', 'precise', 'fact-check', 
            'reliable', 'trustworthy', 'hallucination', 'self-correct'
        ]),
        
        'needs_reasoning': any(word in problem_lower for word in [
            'reasoning', 'multi-step', 'complex', 'analysis', 'planning', 'autonomous', 
            'agent', 'tool', 'workflow', 'orchestration', 'multi-hop', 'chain', 
            'deliberative', 'think', 'analyze'
        ]),
        
        'is_multimodal': multimodal_count >= 1,  # Even one mention is significant
        'multimodal_strength': min(multimodal_count / 3.0, 1.0),  # Strength indicator
        
        'needs_graph': any(word in problem_lower for word in [
            'graph', 'knowledge graph', 'entity', 'entities', 'relationship', 
            'connections', 'network', 'linked', 'ontology', 'semantic web'
        ]),
        
        'needs_distributed': any(word in problem_lower for word in [
            'federated', 'distributed', 'multiple sources', 'silos', 'decentralized',
            'privacy-preserving', 'cross-organization', 'multi-database'
        ]),
        
        'is_simple': any(word in problem_lower for word in [
            'simple', 'basic', 'straightforward', 'faq', 'easy', 'quick', 
            'minimal', 'lightweight'
        ]),
        
        'word_count': len((problem or "").split()),
        'has_multiple_requirements': (
            (problem_lower.count(' and ') + problem_lower.count(' also ') + 
             problem_lower.count(' with ') + problem_lower.count(' plus ')) >= 2
        ),
    }
    
    # Complexity score calculation
    complexity_factors = []
    
    if features['needs_reasoning']:
        complexity_factors.append(0.4)
    if features['has_multiple_requirements']:
        complexity_factors.append(0.25)
    if features['needs_accuracy']:
        complexity_factors.append(0.2)
    if features['word_count'] > 50:
        complexity_factors.append(0.15)
    
    features['complexity_score'] = min(sum(complexity_factors), 1.0)
    
    return features


def boost_scores_by_features(scores: List[Dict], features: dict) -> List[Dict]:
    """
    Intent-driven intelligent boosting system
    """
    boosted = []
    primary_intent = features.get('primary_intent', 'simple')
    intent_confidence = features.get('intent_confidence', 0.5)
    
    # Intent-to-Architecture mapping (what architectures match each intent)
    INTENT_ARCHITECTURE_MAP = {
        'multimodal': {
            'primary': ['multimodal rag', 'multi-modal rag'],
            'secondary': ['hybrid rag', 'agentic rag'],
            'avoid': []
        },
        'memory': {
            'primary': ['memory-augmented rag', 'memory augmented rag'],
            'secondary': ['agentic rag', 'adaptive rag'],
            'avoid': []
        },
        'accuracy_critical': {
            'primary': ['self-rag', 'self rag', 'graph-based rag', 'graph rag'],
            'secondary': ['hybrid rag', 'iterative rag'],
            'avoid': ['standard rag']
        },
        'complex_reasoning': {
            'primary': ['agentic rag', 'graph-based rag', 'graph rag'],
            'secondary': ['iterative rag', 'adaptive rag', 'self-rag'],
            'avoid': ['standard rag']
        },
        'graph_structured': {
            'primary': ['graph-based rag', 'graph rag'],
            'secondary': ['hybrid rag', 'domain-specific'],
            'avoid': []
        },
        'distributed': {
            'primary': ['federated rag'],
            'secondary': ['hybrid rag'],
            'avoid': []
        },
        'iterative': {
            'primary': ['iterative rag'],
            'secondary': ['adaptive rag', 'self-rag'],
            'avoid': []
        },
        'domain_specific': {
            'primary': ['domain-specific', 'knowledge-enhanced rag'],
            'secondary': ['graph-based rag', 'hybrid rag'],
            'avoid': []
        },
        'simple': {
            'primary': ['standard rag'],
            'secondary': ['hybrid rag'],
            'avoid': ['agentic rag', 'federated rag']
        }
    }
    
    intent_map = INTENT_ARCHITECTURE_MAP.get(primary_intent, {})
    primary_archs = [a.lower() for a in intent_map.get('primary', [])]
    secondary_archs = [a.lower() for a in intent_map.get('secondary', [])]
    avoid_archs = [a.lower() for a in intent_map.get('avoid', [])]
    
    for item in scores:
        name_l = item['name'].lower()
        score = float(item.get('final_score', 0.0))
        
        # Strong boost for primary intent matches
        if any(arch in name_l for arch in primary_archs):
            score *= (1.5 + intent_confidence * 0.5)  # 1.5x to 2.0x boost
        
        # Moderate boost for secondary matches
        elif any(arch in name_l for arch in secondary_archs):
            score *= (1.2 + intent_confidence * 0.1)
        
        # Penalty for architectures to avoid
        if any(arch in name_l for arch in avoid_archs):
            score *= 0.6
        
        # Additional multimodal handling (strongest signal)
        if features.get('is_multimodal', False):
            multimodal_strength = features.get('multimodal_strength', 1.0)
            if 'multimodal' in name_l or 'multi-modal' in name_l:
                score *= (1.8 * multimodal_strength)  # Very strong boost
            elif 'standard' in name_l or 'simple' in name_l:
                score *= 0.5  # Strong penalty for simple solutions
        
        # Memory-specific boost
        if features.get('needs_memory', False):
            if 'memory' in name_l:
                score *= 1.4
        
        # Accuracy-critical boost
        if features.get('needs_accuracy', False):
            if 'self' in name_l or 'graph' in name_l:
                score *= 1.3
        
        # Complexity penalty for simple queries
        if features.get('is_simple', False) and features.get('complexity_score', 0.0) < 0.3:
            if 'agentic' in name_l or 'federated' in name_l:
                score *= 0.7
        
        # Clamp score to reasonable range
        item['final_score'] = max(0.0, min(score, 5.0))
        boosted.append(item)
    
    # Re-sort by boosted scores
    boosted.sort(key=lambda x: x['final_score'], reverse=True)
    
    return boosted