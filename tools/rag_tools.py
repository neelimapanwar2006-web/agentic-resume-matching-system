
"""
RAG search tools for the Agentic Resume Matching System.

Integrates the hybrid retrieval pipeline with LangGraph.
"""

from functools import lru_cache

from langchain_core.tools import tool

from config import Config
from rag_pipeline import RAGPipeline


@lru_cache(maxsize=1)
def get_rag_pipeline():
    """Initialize and reuse the RAG pipeline."""

    pipeline = RAGPipeline()
    pipeline.build_index()

    return pipeline


@tool
def search_resumes(
    query: str,
    top_k: int = Config.INITIAL_TOP_K
) -> dict:
    """
    Search candidate resumes using hybrid semantic
    and keyword retrieval.

    Args:
        query: Job requirements, technical skills,
            experience or candidate search criteria.
        top_k: Maximum number of candidates to retrieve.

    Returns:
        Retrieved candidates with resume content,
        source filenames and retrieval scores.
    """

    if not query.strip():
        return {
            "success": False,
            "error": "Search query cannot be empty.",
            "candidates": []
        }

    if not 1 <= top_k <= 100:
        return {
            "success": False,
            "error": "top_k must be between 1 and 100.",
            "candidates": []
        }

    try:
        pipeline = get_rag_pipeline()

        results = pipeline.hybrid_search(
            query=query,
            top_k=top_k
        )

        candidates = []

        for rank, result in enumerate(results, start=1):

            candidates.append({
                "retrieval_rank": rank,
                "candidate_id": result["candidate_id"],
                "filename": result["filename"],
                "content": result["content"],
                "semantic_score": round(
                    result["semantic_score"], 6
                ),
                "keyword_score": round(
                    result["keyword_score"], 6
                ),
                "rrf_score": round(
                    result["rrf_score"], 6
                )
            })

        return {
            "success": True,
            "query": query,
            "total_candidates": len(candidates),
            "candidates": candidates
        }

    except Exception as exc:

        return {
            "success": False,
            "error": str(exc),
            "candidates": []
        }


def refresh_rag_pipeline():
    """Clear cached indexes when resumes change."""

    get_rag_pipeline.cache_clear()


if __name__ == "__main__":

    result = search_resumes.invoke({
        "query": (
            "Frontend developer with React, "
            "JavaScript and 3 years of experience"
        ),
        "top_k": 10
    })

    print("\nRAG SEARCH TOOL TEST")
    print("=" * 50)

    print("Success:", result["success"])

    if result["success"]:

        print(
            "Total candidates:",
            result["total_candidates"]
        )

        for candidate in result["candidates"]:

            print(
                f"Rank: {candidate['retrieval_rank']} | "
                f"ID: {candidate['candidate_id']} | "
                f"RRF: {candidate['rrf_score']}"
            )

    else:
        print("Error:", result["error"])
