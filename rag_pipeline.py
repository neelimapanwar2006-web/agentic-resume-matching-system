
"""
Hybrid RAG pipeline for candidate resume retrieval.

Adapted from Milestone 2 Enterprise RAG Assistant.

Combines:
- SentenceTransformer embeddings
- FAISS semantic search
- BM25 keyword search
- Reciprocal Rank Fusion (RRF)
"""

import re

import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import Config
from tools.file_tools import read_file, list_files


class RAGPipeline:

    def __init__(self):

        self.embedding_model = SentenceTransformer(
            Config.EMBEDDING_MODEL,
            device=Config.EMBEDDING_DEVICE
        )

        self.documents = []
        self.index = None
        self.bm25 = None

    @staticmethod
    def tokenize(text):
        """Tokenize text for keyword search."""

        return re.findall(
            r"[a-zA-Z0-9]+(?:[.+#/-][a-zA-Z0-9+#]+)*",
            text.lower()
        )

    def load_resumes(self):
        """Load resumes using Milestone 1 file tools."""

        documents = []

        files = list_files(str(Config.RESUME_DIR))

        for file in files:

            if "filepath" not in file:
                raise RuntimeError(
                    file.get("error", "Unable to list resumes")
                )

            result = read_file(file["filepath"])

            if not result.get("success"):
                raise RuntimeError(
                    f"Unable to read {file['name']}"
                )

            content = result["content"].strip()

            if not content:
                raise ValueError(
                    f"Empty resume: {file['name']}"
                )

            candidate_match = re.search(
                r"Candidate ID:\s*(CAND_\d+)",
                content
            )

            if not candidate_match:
                raise ValueError(
                    f"Missing candidate ID: {file['name']}"
                )

            candidate_id = candidate_match.group(1)

            documents.append({
                "candidate_id": candidate_id,
                "filename": file["name"],
                "filepath": file["filepath"],
                "content": content
            })

        ids = [
            document["candidate_id"]
            for document in documents
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate candidate IDs found.")

        self.documents = documents

        print(f"Loaded {len(documents)} candidate resumes.")

        return documents

    def build_index(self):
        """Create FAISS and BM25 indexes."""

        self.load_resumes()

        if not self.documents:
            raise ValueError("No resumes available.")

        texts = [
            document["content"]
            for document in self.documents
        ]

        print("Generating resume embeddings...")

        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        tokenized_documents = [
            self.tokenize(text)
            for text in texts
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

        print("FAISS index created successfully.")
        print("BM25 index created successfully.")
        print(f"Indexed candidates: {self.index.ntotal}")

    def _ensure_index(self):
        """Build indexes when required."""

        if self.index is None or self.bm25 is None:
            self.build_index()

    def semantic_search(self, query, top_k=10):
        """Retrieve candidates using semantic similarity."""

        if not query.strip() or top_k <= 0:
            return []

        self._ensure_index()

        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        top_k = min(top_k, len(self.documents))

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index < 0:
                continue

            document = self.documents[int(index)]

            results.append({
                **document,
                "semantic_score": float(score)
            })

        return results

    def keyword_search(self, query, top_k=10):
        """Retrieve candidates using BM25."""

        if not query.strip() or top_k <= 0:
            return []

        self._ensure_index()

        tokens = self.tokenize(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        results = []

        for index in ranked_indices:

            if scores[index] <= 0:
                continue

            document = self.documents[int(index)]

            results.append({
                **document,
                "keyword_score": float(scores[index])
            })

            if len(results) >= top_k:
                break

        return results

    def hybrid_search(self, query, top_k=10):
        """Combine semantic and keyword rankings using RRF."""

        if not query.strip() or top_k <= 0:
            return []

        self._ensure_index()

        retrieval_k = min(
            top_k * 3,
            len(self.documents)
        )

        semantic_results = self.semantic_search(
            query,
            top_k=retrieval_k
        )

        keyword_results = self.keyword_search(
            query,
            top_k=retrieval_k
        )

        combined = {}

        def add_results(results, source):

            for rank, item in enumerate(results, start=1):

                candidate_id = item["candidate_id"]

                if candidate_id not in combined:

                    combined[candidate_id] = {
                        **item,
                        "semantic_score": 0.0,
                        "keyword_score": 0.0,
                        "rrf_score": 0.0
                    }

                combined[candidate_id]["rrf_score"] += (
                    1 / (60 + rank)
                )

                score_key = f"{source}_score"

                combined[candidate_id][score_key] = (
                    item[score_key]
                )

        add_results(semantic_results, "semantic")
        add_results(keyword_results, "keyword")

        ranked = sorted(
            combined.values(),
            key=lambda item: (
                -item["rrf_score"],
                item["candidate_id"]
            )
        )

        return ranked[:top_k]


if __name__ == "__main__":

    pipeline = RAGPipeline()

    pipeline.build_index()

    query = (
        "Frontend developer with React, JavaScript, "
        "REST API and 3 years of experience"
    )

    print(f"\nSearch query: {query}")

    results = pipeline.hybrid_search(
        query,
        top_k=Config.INITIAL_TOP_K
    )

    print("\nTOP CANDIDATE MATCHES")
    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Candidate: {result['candidate_id']}")
        print(f"File: {result['filename']}")

        print(
            f"Semantic score: "
            f"{result['semantic_score']:.4f}"
        )

        print(
            f"Keyword score: "
            f"{result['keyword_score']:.4f}"
        )

        print(
            f"RRF score: "
            f"{result['rrf_score']:.5f}"
        )

    print(f"\nTotal retrieved: {len(results)}")
