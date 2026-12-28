import os, re, glob, zlib
import numpy as np
from rank_bm25 import BM25Okapi

def tokens(text):
    return re.findall(r"\w+", text.lower())

def chunk(text, size=120):
    chunks, current = [], []
    for para in re.split(r"\n\s*\n", text):
        words = para.split()
        if current and len(current) + len(words) > size:
            chunks.append(" ".join(current))
            current = []
        current += words
        while len(current) > size:
            chunks.append(" ".join(current[:size]))
            current = current[size:]
    if current:
        chunks.append(" ".join(current))
    return chunks

def read(path):
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    with open(path, encoding="utf-8-sig") as f:
        return f.read()

class Embedder:
    def __init__(self):
        self.fake = os.getenv("EMBEDDER") == "hash"  # offline testing only
        if not self.fake:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    def __call__(self, texts):
        if not self.fake:
            return self.model.encode(texts, normalize_embeddings=True)
        out = np.zeros((len(texts), 256))
        for i, t in enumerate(texts):
            for w in tokens(t):
                out[i, zlib.crc32(w.encode()) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

class Reranker:
    def __init__(self):
        self.off = os.getenv("EMBEDDER") == "hash" or os.getenv("RERANK") == "0"
        if not self.off:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def __call__(self, query, chunks):
        if self.off:
            return chunks
        scores = self.model.predict([(query, c["text"]) for c in chunks])
        floor = float(os.getenv("MIN_SCORE", "-5"))  # drop unrelated chunks
        return [chunks[i] for i in np.argsort(-scores) if scores[i] >= floor]

class Index:
    def __init__(self, folder="data"):
        self.chunks = []
        for path in sorted(glob.glob(f"{folder}/*.txt") + glob.glob(f"{folder}/*.pdf")):
            self.chunks += [{"source": os.path.basename(path), "text": c} for c in chunk(read(path))]
        if not self.chunks:
            raise RuntimeError(f"No readable .txt or .pdf files in {folder}/")
        texts = [c["text"] for c in self.chunks]
        self.embed = Embedder()
        self.vectors = self.embed(texts)
        self.rerank = Reranker()
        self.bm25 = BM25Okapi([tokens(t) for t in texts])

    def search(self, query, k=4):
        rankings = [np.argsort(-(self.vectors @ self.embed([query])[0])),
                    np.argsort(-self.bm25.get_scores(tokens(query)))]
        scores = {}
        for ranking in rankings:  # reciprocal rank fusion
            for rank, i in enumerate(ranking[:20]):
                scores[i] = scores.get(i, 0) + 1 / (60 + rank)
        candidates = [self.chunks[i] for i in sorted(scores, key=scores.get, reverse=True)[:20]]
        return self.rerank(query, candidates)[:k]
