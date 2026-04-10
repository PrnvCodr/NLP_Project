import os
import requests
from conllu import parse_incr
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Optional

DATA_DIR = Path(__file__).parent.parent / "data"

UD_TREEBANKS = {
    "en": {
        "name": "English-EWT",
        "train": "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/en_ewt-ud-train.conllu",
    },
    "de": {
        "name": "German-GSD",
        "train": "https://raw.githubusercontent.com/UniversalDependencies/UD_German-GSD/master/de_gsd-ud-train.conllu",
    },
    "fr": {
        "name": "French-GSD",
        "train": "https://raw.githubusercontent.com/UniversalDependencies/UD_French-GSD/master/fr_gsd-ud-train.conllu",
    }
}

def download_treebank(lang: str, split: str = "train") -> Path:
    if lang not in UD_TREEBANKS:
        raise ValueError(f"Language '{lang}' not configured.")
    
    url = UD_TREEBANKS[lang][split]
    filename = url.split("/")[-1]
    local_path = DATA_DIR / filename
    
    if local_path.exists():
        print(f"  [cache] {filename} already downloaded.")
        return local_path
        
    print(f"  [download] Fetching {filename} from Universal Dependencies...")
    os.makedirs(DATA_DIR, exist_ok=True)
    
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    
    with open(local_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            
    return local_path

def load_treebank(lang: str, split: str = "train", max_sents: Optional[int] = None) -> List[Dict]:
    path = download_treebank(lang, split)
    sentences = []
    
    print(f"  [parse] Loading {path.name} ...")
    with open(path, "r", encoding="utf-8") as f:
        for i, sent in enumerate(tqdm(parse_incr(f), desc=f"  Parsing {lang.upper()}")):
            if max_sents and i >= max_sents:
                break
                
            tokens = []
            for token in sent:
                if isinstance(token["id"], tuple):
                    continue
                    
                tokens.append({
                    "id": token["id"],
                    "form": token["form"],
                    "lemma": token["lemma"],
                    "upos": token["upos"],
                    "feats": token["feats"] or {},
                    "head": token["head"],
                    "deprel": token["deprel"],
                })
                
            if tokens:
                sentences.append({
                    "sent_id": sent.metadata.get("sent_id", str(i)),
                    "text": sent.metadata.get("text", ""),
                    "tokens": tokens,
                })
                
    print(f"  [ok] Loaded {len(sentences)} sentences from {lang.upper()} treebank.")
    return sentences
