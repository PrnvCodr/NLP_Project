import argparse
import sys
from pathlib import Path
import pandas as pd

from src import data_loader, pattern_extractor, pattern_miner, statistical_analysis, cross_lingual, visualizer, pattern_classifier, report_generator

def main():
    parser = argparse.ArgumentParser(description="Morphosyntactic Pattern Mining Pipeline (UD)")
    parser.add_argument("--lang", type=str, default="en", help="Language code (en, de, fr)")
    parser.add_argument("--max-sents", type=int, default=5000, help="Max sentences to parse")
    parser.add_argument("--cross-lingual", action="store_true", help="Run cross lingual comparison")
    
    args = parser.parse_args()
    
    print("\n" + "="*50)
    print("  MORPHOSYNTACTIC PATTERN MINING PIPELINE (UD)")
    print("="*50 + "\n")
    
    cross_df = None
    if args.cross_lingual:
        cross_df = cross_lingual.run_cross_lingual_comparison(max_sents=2000)
        visualizer.plot_cross_lingual_matrix(cross_df)
    
    print(f"\n[+] Processing {args.lang.upper()} Treebank (max_sents={args.max_sents})")
    try:
        sentences = data_loader.load_treebank(args.lang, max_sents=args.max_sents)
    except Exception as e:
        print(f"Error loading treebank: {e}")
        sys.exit(1)
        
    print("\n[+] Extracting Patterns...")
    patterns = pattern_extractor.extract_all_patterns(sentences)
    
    print("\n[+] Mining Frequent Morphological Itemsets (FP-Growth)...")
    rules = pattern_miner.mine_morphological_rules(patterns["morph_combos"], min_support=0.01, min_confidence=0.7)
    
    print("[+] Computing Pointwise Mutual Information (PMI)...")
    stats = statistical_analysis.analyze_patterns(patterns)
    
    # Train the innovative classifier
    pattern_classifier.train_grammar_classifier(sentences)
    
    print("\n[+] Generating Visualizations...")
    visualizer.plot_pos_distribution(patterns["unigrams"], args.lang)
    visualizer.plot_dependency_heatmap(patterns["dep_triples"], args.lang)
    
    if sentences and len(sentences) > 0:
        visualizer.draw_dependency_tree(sentences[0]["tokens"])
        
    print("[+] Compiling Markdown Report...")
    report_generator.generate_report(args.lang, sentences, patterns, rules, stats, cross_df)
    
    print("\n[✓] Pipeline Complete. Check the 'analysis' folder for outputs.")

if __name__ == "__main__":
    main()
