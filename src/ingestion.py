import numpy as np
from openai import OpenAI

client = OpenAI()  # Reads OPENAI_API_KEY from environment

docs = [
    "Refunds are available within 30 days of purchase with a valid receipt.",
    "Standard shipping takes 3 to 5 business days; express takes 1 to 2 days.",
    "Customer support is available Monday through Friday from 9 AM to 6 PM.",
]


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embeds and L2-normalizes texts so dot products equal cosine similarity."""
    if not texts:
        return np.array([], dtype=np.float32)
    res = client.embeddings.create(model="text-embedding-3-small", input=texts)
    embs = np.array([item.embedding for item in res.data], dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / np.maximum(norms, 1e-10)


def retrieve(
    query: str,
    chunks: list[str],
    chunk_embs: np.ndarray,
    top_k: int = 2,
    min_score: float = 0.25,
) -> list[str]:
    """Retrieves top_k relevant chunks above the minimum similarity threshold."""
    if len(chunks) == 0:
        return []
    q_emb = embed_texts([query])[0]
    # Because embeddings are pre-normalized, dot product == cosine similarity
    scores = chunk_embs @ q_emb
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices if scores[i] >= min_score]


