import numpy as np
from openai import OpenAI

client = OpenAI()  # Reads OPENAI_API_KEY from environment

docs = [
    "Refunds are available within 30 days of purchase with a valid receipt.",
    "Standard shipping takes 3 to 5 business days; express takes 1 to 2 days.",
    "Customer support is available Monday through Friday from 9 AM to 6 PM.",
]


def embed_texts(texts: list[str]) -> np.ndarray:
    res = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return np.array([item.embedding for item in res.data], dtype=np.float32)


def retrieve(query: str, chunks: list[str], chunk_embs: np.ndarray, top_k: int = 2) -> list[str]:
    q_emb = embed_texts([query])[0]
    scores = (chunk_embs @ q_emb) / (
        np.linalg.norm(chunk_embs, axis=1) * np.linalg.norm(q_emb) + 1e-10
    )
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]


def answer_question(query: str, chunks: list[str], chunk_embs: np.ndarray) -> str:
    context = "\n".join(f"- {c}" for c in retrieve(query, chunks, chunk_embs))
    prompt = (
        "Answer the question using only the context below. "
        "If the answer isn't in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    resp = client.responses.create(model="gpt-4o-mini", input=prompt)
    return resp.output_text


doc_embeddings = embed_texts(docs)
print(answer_question("How long does express shipping take?", docs, doc_embeddings))
