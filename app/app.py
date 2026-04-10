import os
from flask import Flask, render_template, jsonify
from pathlib import Path

app = Flask(__name__)
from flask_cors import CORS
CORS(app)

DATA_DIR = Path(__file__).parent.parent / "analysis"

@app.route('/')
def home():
    """Render the main interactive dashboard."""
    return render_template('index.html')

@app.route('/api/stats/<lang>')
def get_stats(lang):
    images = []
    
    pos_dist = f"pos_dist_{lang.replace('_cross_lingual_base','')}.png"
    if (DATA_DIR / pos_dist).exists():
        images.append({"id": "pos-dist", "title": "POS Distribution", "url": f"/static/analysis/{pos_dist}"})
        
    dep_heatmap = f"dep_heatmap_{lang.replace('_cross_lingual_base','')}.png"
    if (DATA_DIR / dep_heatmap).exists():
        images.append({"id": "dep-heatmap", "title": "Dependency Heatmap", "url": f"/static/analysis/{dep_heatmap}"})
        
    cross_sim = "cross_lingual_sim_heatmap.png"
    if (DATA_DIR / cross_sim).exists():
        images.append({"id": "cross-sim", "title": "Cross-Lingual Typology", "url": f"/static/analysis/{cross_sim}"})
        
    sample_tree = "sample_tree.png"
    if (DATA_DIR / sample_tree).exists():
        images.append({"id": "sample-tree", "title": "Sample Morphosyntax Tree", "url": f"/static/analysis/{sample_tree}"})

    return jsonify({"lang": lang, "images": images})

if __name__ == '__main__':
    app.static_folder = str(DATA_DIR.parent)
    app.static_url_path = '/static'
    print("[*] Starting Morphosyntactic Explorer Dashboard...")
    app.run(debug=True, port=5000)
