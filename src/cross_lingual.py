from typing import List, Dict, Set
import pandas as pd
from pathlib import Path

from src import data_loader, pattern_extractor

def _get_top_n_patterns(counter, n=100) -> Set:
    return set(item for item, count in counter.most_common(n))

def jaccard_similarity(set1: Set, set2: Set) -> float:
    if not set1 or not set2:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union

def run_cross_lingual_comparison(langs: List[str] = ["en", "de", "fr"], max_sents: int = 2000) -> pd.DataFrame:
    print(f"\n[+] Running Cross-Lingual Comparison across: {langs}")
    
    # Store top 100 dependency triples for each language
    lang_patterns = {}
    
    for lang in langs:
        sents = data_loader.load_treebank(lang, split="train", max_sents=max_sents)
        patterns = pattern_extractor.extract_all_patterns(sents)
        
        # We use dependency triples as the strongest syntactic footprint
        top_triples = _get_top_n_patterns(patterns["dep_triples"], n=100)
        lang_patterns[lang] = top_triples
        
    # Build Jaccard Matrix
    matrix = []
    for lang1 in langs:
        row = {}
        for lang2 in langs:
            sim = jaccard_similarity(lang_patterns[lang1], lang_patterns[lang2])
            row[lang2] = round(sim, 3)
        matrix.append(row)
        
    df = pd.DataFrame(matrix, index=langs)
    return df
