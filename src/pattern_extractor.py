from typing import List, Dict, Any, Tuple
from collections import Counter

def extract_pos_ngrams(sentences: List[Dict], n: int = 2) -> Counter:
    """Extract sequences of n consecutive UPOS tags."""
    ngrams = Counter()
    for sent in sentences:
        tokens = sent["tokens"]
        pos_tags = [t["upos"] for t in tokens if t["upos"] is not None]
        for i in range(len(pos_tags) - n + 1):
            ngram = tuple(pos_tags[i:i+n])
            ngrams[ngram] += 1
    return ngrams

def extract_dependency_triples(sentences: List[Dict]) -> Counter:
    """Extract (Head UPOS, dependency relation, Dependent UPOS)."""
    triples = Counter()
    for sent in sentences:
        tokens = sent["tokens"]
        id_to_upos = {t["id"]: t["upos"] for t in tokens}
        # Add root token logic
        id_to_upos[0] = "ROOT"
        
        for t in tokens:
            head_id = t["head"]
            if head_id is not None and head_id in id_to_upos:
                head_pos = id_to_upos[head_id]
                dep_pos = t["upos"]
                rel = t["deprel"]
                triples[(head_pos, rel, dep_pos)] += 1
    return triples

def extract_morphological_combinations(sentences: List[Dict]) -> List[List[str]]:
    """Extract all morphological features applied to a single token, as itemsets."""
    transactions = []
    for sent in sentences:
        tokens = sent["tokens"]
        for t in tokens:
            if t["feats"]:
                combo = [f"{k}={v}" for k, v in t["feats"].items()]
                if len(combo) > 1:
                    transactions.append(sorted(combo))
    return transactions

def extract_enriched_pos(sentences: List[Dict]) -> Counter:
    """Extract POS tags enriched with primary morphology (e.g. NOUN[Number=Sing])."""
    enriched = Counter()
    for sent in sentences:
        for t in sent["tokens"]:
            base = t["upos"]
            feats = t["feats"]
            suffix = ""
            if base == "NOUN" and "Number" in feats:
                suffix = f"[Num={feats['Number']}]"
            elif base == "VERB" and "Tense" in feats:
                suffix = f"[Tns={feats['Tense']}]"
            elif base == "PRON" and "Case" in feats:
                suffix = f"[Case={feats['Case']}]"
                
            enriched_tag = f"{base}{suffix}"
            enriched[enriched_tag] += 1
    return enriched

def extract_all_patterns(sentences: List[Dict]) -> Dict[str, Any]:
    print("  -> Extracting POS n-grams (1,2,3)...")
    unigrams = extract_pos_ngrams(sentences, 1)
    bigrams = extract_pos_ngrams(sentences, 2)
    trigrams = extract_pos_ngrams(sentences, 3)
    
    print("  -> Extracting dependency triples...")
    dep_triples = extract_dependency_triples(sentences)
    
    print("  -> Extracting morphological feature combinations...")
    morph_combos = extract_morphological_combinations(sentences)
    
    print("  -> Extracting enriched bigrams...")
    enriched_pos = extract_enriched_pos(sentences)
    
    return {
        "unigrams": unigrams,
        "bigrams": bigrams,
        "trigrams": trigrams,
        "dep_triples": dep_triples,
        "morph_combos": morph_combos,
        "enriched_pos": enriched_pos
    }
