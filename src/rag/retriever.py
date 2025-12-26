import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class VectorRetriever:
    def __init__(self, chunks, model_name="all-MiniLM-L6-v2"):
        """
        chunks: list of dicts with keys: text, source, page
        """
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)

        self.embeddings = self.model.encode(
            [c["text"] for c in chunks],
            show_progress_bar=True
        )

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(self.embeddings))

    def search(self, query, top_k=5):
        query_vec = self.model.encode([query])
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for idx in indices[0]:
            results.append(self.chunks[idx])

        return results
