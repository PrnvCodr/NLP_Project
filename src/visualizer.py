import matplotlib
# Prevent GUI lockup when generating plots in CLI mode
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import pandas as pd
from pathlib import Path
from collections import Counter
import warnings

# Suppress annoying pandas/seaborn warnings about future updates
warnings.filterwarnings('ignore', category=FutureWarning)

OUT_DIR = Path(__file__).parent.parent / "analysis"
OUT_DIR.mkdir(exist_ok=True)

def plot_pos_distribution(unigrams: Counter, lang: str):
    """Plot the distribution of top UPOS tags."""
    top_pos = unigrams.most_common(15)
    df = pd.DataFrame(top_pos, columns=["UPOS", "Count"])
    
    plt.figure(figsize=(10, 6))
    
    # We must format to string since UPOS tuples extract as (UPOS,)
    df["UPOS"] = df["UPOS"].apply(lambda x: x[0])
    
    sns.barplot(data=df, x="UPOS", y="Count", palette="viridis")
    plt.title(f"{lang.upper()} - Universal POS Translation frequencies")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    save_path = OUT_DIR / f"pos_dist_{lang.replace('_cross_lingual_base','')}.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_dependency_heatmap(dep_triples: Counter, lang: str):
    """Plot heatmap of head -> dependent relationships."""
    top_triples = dep_triples.most_common(50)
    data = []
    for (head, rel, dep), count in top_triples:
        data.append({"Head": head, "Dependent": dep, "Count": count})
        
    df = pd.DataFrame(data)
    if df.empty:
        return
        
    pivot = df.pivot_table(index="Head", columns="Dependent", values="Count", aggfunc="sum", fill_value=0)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={'label': 'Frequency'})
    plt.title(f"Head-Dependent Correlation Matrix ({lang.upper()})")
    plt.tight_layout()
    
    save_path = OUT_DIR / f"dep_heatmap_{lang.replace('_cross_lingual_base','')}.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_cross_lingual_matrix(df: pd.DataFrame):
    """Plot the Jaccard similarity matrix built in cross_lingual.py."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(df, annot=True, cmap="coolwarm", vmin=0, vmax=1)
    plt.title("Cross-Lingual Typological Similarity (Jaccard)")
    plt.tight_layout()
    
    plt.savefig(OUT_DIR / "cross_lingual_sim_heatmap.png", dpi=300)
    plt.close()

def draw_dependency_tree(sentence_tokens: list):
    """Draw a network graph of a single dependency tree for the dashboard."""
    G = nx.DiGraph()
    
    labels = {}
    for token in sentence_tokens:
        G.add_node(token['id'])
        labels[token['id']] = f"{token['form']}\n({token['upos']})"
        
        if token['head'] != 0 and token['head'] is not None:
            G.add_edge(token['head'], token['id'], label=token['deprel'])
            
    # Add dummy root node for visualization
    G.add_node(0)
    labels[0] = "ROOT"
            
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(12, 8))
    
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color="#4A90E2", alpha=0.8)
    nx.draw_networkx_labels(G, pos, labels, font_size=10, font_weight="bold", font_color="white")
    
    nx.draw_networkx_edges(G, pos, edge_color="#9CA3AF", arrows=True, arrowsize=20)
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color="red")
    
    plt.title("Sample Dependency Tree Architecture")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sample_tree.png", dpi=300)
    plt.close()
