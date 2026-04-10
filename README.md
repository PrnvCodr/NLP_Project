# Morphosyntactic Pattern Mining

Extracting typological structures and hidden grammatical algorithms using Universal Dependencies.

## Project Overview
This project builds an automated, end-to-end NLP data-mining pipeline. Traditional NLP tasks often rely on "Bag-of-Words" models which classify text based on vocabulary frequency. This project completely ignores vocabulary. Instead, it extracts the underlying *structural syntax* of a sentence.

By utilizing the Universal Dependencies (UD) framework (Nivre et al., 2016), we standardized grammar annotations across multiple languages (English, German, French).

We applied data mining algorithms (FP-Growth) and statistical measures (Pointwise Mutual Information - PMI) to mathematically prove the existence of grammatical rules, rather than relying on assumed linguistic conventions.

## Features
- **Scalable Extraction Engine:** Parses massive raw `.conllu` datasets into searchable Python dictionaries.
- **Multimodal Mining:** Extracts 5 distinct morphosyntactic patterns (N-grams, dependency triples, morphological feature variants, etc.).
- **Machine Learning Integration:** Uses extracted grammatical topologies as numerical features to train a Logistic Regression classifier, proving that structural grammar alone carries a sufficient "fingerprint" to classify text genres.
- **Cross-Lingual Typology:** Automatically computes Jaccard Similarity matrices between languages to prove structural overlap between distinct human language families.
- **Interactive UI:** Hosts a full-stack Flask Dashboard to visually explore Dependency Networks and Correlation Heatmaps.

## Setup Instructions

1. `pip install -r requirements.txt`
2. `python run_analysis.py --lang en` (Or --lang de, --lang fr)
3. `python run_analysis.py --cross-lingual` (To generate the Jaccard Matrix)
4. `python app/app.py` (To view the graphical results in your browser)
