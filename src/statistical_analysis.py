import math
from collections import Counter
from typing import Dict, List, Tuple

def calculate_pmi(bigrams: Counter, unigrams: Counter) -> List[Tuple[str, int, float]]:
    """Calculate Pointwise Mutual Information for POS bigrams."""
    
    # Calculate totals securely to avoid ZeroDivision
    total_bigrams = sum(bigrams.values())
    total_unigrams = sum(unigrams.values())
    
    if total_bigrams == 0 or total_unigrams == 0:
        return []

    pmi_scores = []
    
    # PMI calculation
    for (w1, w2), count in bigrams.items():
        if count < 5:  # Noise filtering threshold
            continue
            
        p_xy = count / total_bigrams
        p_x = unigrams[(w1,)] / total_unigrams
        p_y = unigrams[(w2,)] / total_unigrams
        
        pmi = math.log2(p_xy / (p_x * p_y))
        bigram_str = f"{w1} {w2}"
        pmi_scores.append((bigram_str, count, round(pmi, 2)))
        
    # Sort descending by PMI score
    return sorted(pmi_scores, key=lambda x: x[2], reverse=True)

def analyze_patterns(patterns: Dict) -> Dict:
    """Wrapper that conducts multiple statistical analysis tests."""
    unigrams = patterns["unigrams"]
    bigrams = patterns["bigrams"]
    
    pmi_results = calculate_pmi(bigrams, unigrams)
    
    return {
        "pmi_bigrams": pmi_results
    }
