import re
import numpy as np

def extract_title_features(titles):
    """Osam karakteristika dostupnih iz naslova."""
    return np.asarray([[len(t.split()),len(t),bool(re.search(r'\d',t)),bool(re.search(r'[^\w\s]',t)),max(map(len,t.split()),default=0),bool(re.search(r'\b[A-Z]{2,}\b',t)),sum(c.isdigit() for c in t),sum(c.isupper() for c in t)] for t in titles],dtype=float)
