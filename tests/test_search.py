import numpy as np

import search
from search import search_documents


class FakeModel:
    def encode(self, texts):
        return np.array([[0.1, 0.2, 0.3]], dtype="float32")


class FakeIndex:
    def search(self, query_embedding, top_k):
        scores = np.array([[0.9, 0.7, 0.2]], dtype="float32")
        indices = np.array([[0, 1, 2]], dtype="int64")

        return scores[:, :top_k], indices[:, :top_k]


def test_search_returns_top_results():
    search.model = FakeModel()

    documents = [
        {"id": 1, "text": "Docker manages containers."},
        {"id": 2, "text": "Kubernetes orchestrates containers."},
        {"id": 3, "text": "Python is a programming language."}
    ]

    results = search_documents(
        "How do I manage containers?",
        documents,
        FakeIndex(),
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["document"]["id"] == 1
    assert results[1]["document"]["id"] == 2


def test_search_returns_similarity_scores():
    search.model = FakeModel()

    documents = [
        {"id": 1, "text": "Docker manages containers."},
        {"id": 2, "text": "Kubernetes orchestrates containers."},
        {"id": 3, "text": "Python is a programming language."
        }
    ]

    results = search_documents(
        "Container management",
        documents,
        FakeIndex(),
        top_k=2
    )

    assert abs(results[0]["score"] - 0.9) < 0.0001
    assert abs(results[1]["score"] - 0.7) < 0.0001