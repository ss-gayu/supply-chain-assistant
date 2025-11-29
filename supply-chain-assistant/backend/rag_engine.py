import os
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    import faiss
except Exception:
    # Fallback if heavy libs not installed
    SentenceTransformer = None
    np = None
    faiss = None

DATA_PATH = os.path.join(os.path.dirname(__file__),'..','data','shipments_sample.csv')
_chunks = []
# Simple ingest: read CSV lines as "chunks"
def ingest():
    global _chunks
    _chunks = []
    if not os.path.exists(DATA_PATH):
        return
    with open(DATA_PATH,'r',encoding='utf-8') as fh:
        lines = fh.read().strip().splitlines()
    headers = lines[0]
    for r in lines[1:]:
        _chunks.append(r)
    # If embeddings libs available, build index (not persisted)
    if SentenceTransformer and faiss and np:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embs = model.encode(_chunks).astype('float32')
        idx = faiss.IndexFlatL2(embs.shape[1])
        idx.add(embs)
        return idx
    return None

_index = ingest()

def answer_query(q):
    # If vector index available, do nearest search
    if _index is not None:
        try:
            model = SentenceTransformer('all-MiniLM-L6-v2')
            v = model.encode([q]).astype('float32')
            D,I = _index.search(v, k=1)
            context = _chunks[I[0][0]]
        except Exception:
            context = _chunks[0] if _chunks else ''
    else:
        # fallback: simple keyword match
        context = ''
        for c in _chunks:
            if any(tok.lower() in c.lower() for tok in q.split()):
                context = c; break
        if not context and _chunks:
            context = _chunks[0]
    # Simple mock answer using context
    return f"MOCK ANSWER based on: {context[:200]}"
