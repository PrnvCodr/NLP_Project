from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np
from typing import List, Dict

def train_grammar_classifier(sentences: List[Dict]):
    """Train a classifier to predict genre/source based ONLY on structural grammar."""
    
    print("\n[+] Innovation: Training Vocabulary-Blind Grammar Classifier...")
    
    # We must have labels to train. We'll derive dummy 'genres' from sent_id prefixes if available,
    # or just demonstrate the pipeline structure.
    features = []
    labels = []
    
    for sent in sentences:
        # Simple heuristic to guess 'genre' from English-EWT sent_ids (e.g., reviews-xxx, emails-xxx)
        sent_id = sent.get("sent_id", "")
        genre = sent_id.split("-")[0] if "-" in sent_id else "unknown"
        labels.append(genre)
        
        # Build binary feature dict of pure grammar
        feature_dict = {}
        for token in sent["tokens"]:
            # Feature: UPOS
            feature_dict[f"HAS_POS_{token['upos']}"] = 1
            # Feature: Deprel
            feature_dict[f"HAS_REL_{token['deprel']}"] = 1
            # Feature: Morphology
            for k, v in token['feats'].items():
                feature_dict[f"HAS_FEAT_{k}_{v}"] = 1
                
        features.append(feature_dict)
        
    vec = DictVectorizer(sparse=False)
    X = vec.fit_transform(features)
    y = np.array(labels)
    
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print("  [skip] Dataset lacks distinct genre labels in sent_id for classification.")
        return
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    
    acc = clf.score(X_test, y_test)
    print(f"  -> Model Accuracy (using purely structural features): {acc:.2f}")
    
    # Get top predictive grammar features
    feature_names = vec.get_feature_names_out()
    
    if len(unique_classes) == 2:
        top_indices = np.argsort(clf.coef_[0])[-5:]
        print("  -> Top predictive grammatical features:")
        for idx in top_indices:
            print(f"      - {feature_names[idx]}")
    else:
        # Multiclass
        print("  -> Top predictive grammatical features (Multiclass):")
        for i, class_name in enumerate(clf.classes_):
            top_idx = np.argsort(clf.coef_[i])[-3:]
            print(f"      Class '{class_name}': {[feature_names[j] for j in top_idx]}")
