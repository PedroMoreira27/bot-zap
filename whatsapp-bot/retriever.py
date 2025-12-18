import os
import json
import subprocess
from typing import List, Optional

try:
    from sentence_transformers import SentenceTransformer
except:
    SentenceTransformer = None

try:
    import numpy as np
except:
    np = None

try:
    import faiss
except:
    faiss = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LLAMA_BIN = os.path.join(BASE_DIR, "llama.cpp", "llama-run.exe")
LLAMA_MODEL = os.path.join(BASE_DIR, "models", "meta-llama-3.1-8b-instruct-q4_k_m.gguf")


# ===============================
# LLM LOCAL
# ===============================
def synthesize_with_local_llm(prompt: str, timeout: int = 60) -> Optional[str]:
    try:
        cmd = [LLAMA_BIN, LLAMA_MODEL, prompt]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

        output = (result.stdout or "").strip()
        if not output:
            return None

        # limpeza básica
        return output.encode("utf-8", errors="ignore").decode("utf-8").strip()

    except Exception as e:
        print("❌ Erro LLaMA:", e)
        return None


# ===============================
# RETRIEVER
# ===============================
class Retriever:
    def __init__(self, index_dir="index_data"):
        self.passages = []

        passages_path = os.path.join(index_dir, "passages.json")

        if os.path.exists(passages_path):
            with open(passages_path, "r", encoding="utf-8") as f:
                self.passages = json.load(f)
        else:
            kb = os.path.join(BASE_DIR, "knowledge.txt")
            if os.path.exists(kb):
                with open(kb, "r", encoding="utf-8") as f:
                    raw = f.read()
                sections = [s.strip() for s in raw.split("===") if s.strip()]
                self.passages = [{"text": s} for s in sections]

    def query(self, text: str, top_k: int = 3) -> List[dict]:
        text = text.lower()
        scored = []

        for idx, p in enumerate(self.passages):
            content = p.get("text", "").lower()
            score = sum(content.count(w) for w in text.split())
            if score > 0:
                scored.append({
                    "id": idx,
                    "text": p["text"],
                    "score": score
                })

        scored.sort(key=lambda x: x["score"], reverse=True)

        if not scored:
            return [{
                "id": 0,
                "text": self.passages[0]["text"],
                "score": 0
            }] if self.passages else []

        return scored[:top_k]


def fallback_template(question: str, hits: List[dict], locale="pt") -> str:
    if not hits:
        return "Desculpe, não encontrei informações sobre isso."

    return hits[0]["text"]
