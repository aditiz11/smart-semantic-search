import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


model = None


def get_model():
    global model

    if model is None:
        model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            local_files_only=True
        )

    return model


def create_search_index(documents):
    texts = [document["text"] for document in documents]

    embeddings = get_model().encode(texts)
    embeddings = np.array(embeddings, dtype="float32")

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


def search_documents(query, documents, index, top_k=3):
    query_embedding = get_model().encode([query])
    query_embedding = np.array(query_embedding, dtype="float32")

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, position in zip(scores[0], indices[0]):
        if position != -1:
            results.append({
                "document": documents[position],
                "score": float(score)
            })

    return results