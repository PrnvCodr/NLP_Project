import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules
from typing import List, Dict

def mine_morphological_rules(transactions: List[List[str]], min_support: float = 0.01, min_confidence: float = 0.8) -> pd.DataFrame:
    """Use FP-Growth to find association rules between morphological features."""
    if not transactions:
        print("  [warn] No morphological transactions to mine.")
        return pd.DataFrame()
        
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    
    frequent_itemsets = fpgrowth(df, min_support=min_support, use_colnames=True)
    
    if frequent_itemsets.empty:
        print("  [warn] No frequent itemsets found above support threshold.")
        return pd.DataFrame()
        
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    if rules.empty:
        return pd.DataFrame()
        
    # Format the rules for clean output
    rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(list(x)))
    rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(list(x)))
    
    return rules.sort_values("confidence", ascending=False)
