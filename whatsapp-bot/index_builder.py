# index_builder.py
import os
import json
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from tqdm import tqdm

# 🔒 Caminhos absolutos baseados no arquivo
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(BASE_DIR, "knowledge.txt")
OUTPUT_DIR = os.path.join(BASE_DIR, "index_data")

EMBED_MODEL = "all-MiniLM-L6-v2"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_kb(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    raw_sections = [s.strip() for s in text.split("===") if s.strip()]
    docs = []
    for sec in raw_sections:
        docs.append(sec.replace("\n\n", " ").strip())
    return docs

def chunk_text(text, max_tokens=200):
    sentences = [s.strip() for s in text.split('.') if s.strip()]
    chunks, cur = [], []
    cur_len = 0

    for s in sentences:
        cur.append(s)
        cur_len += len(s.split())
        if cur_len >= max_tokens:
            chunks.append('. '.join(cur) + '.')
            cur, cur_len = [], 0

    if cur:
        chunks.append('. '.join(cur) + '.')
    return chunks

def build_index():
    docs = load_kb(KB_PATH)
    model = SentenceTransformer(EMBED_MODEL)

    passages = []
    for d in docs:
        chunks = chunk_text(d, max_tokens=120)
        for c in chunks:
            passages.append({"text": c, "meta": {"source": "knowledge.txt"}})

    texts = [p["text"] for p in passages]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(OUTPUT_DIR, "faiss.index"))
    np.save(os.path.join(OUTPUT_DIR, "embeddings.npy"), embeddings)

    with open(os.path.join(OUTPUT_DIR, "passages.json"), "w", encoding="utf-8") as f:
        json.dump(passages, f, ensure_ascii=False, indent=2)

    print("Index salvo com sucesso em:", OUTPUT_DIR)

if __name__ == "__main__":
    build_index()
