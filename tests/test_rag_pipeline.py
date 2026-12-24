
"""Automated tests for the hybrid RAG pipeline."""

from unittest.mock import MagicMock

import numpy as np
import pytest

import rag_pipeline

from rag_pipeline import RAGPipeline
from tools import rag_tools


# --------------------------------------------------
# 1. TEST FIXTURES
# --------------------------------------------------

@pytest.fixture
def mock_embedding_model(monkeypatch):
    """Provide deterministic embeddings without model downloads."""

    model = MagicMock()

    def fake_encode(texts, **kwargs):

        vectors = []

        for text in texts:

            text = text.lower()

            if "react" in text:
                vector = [1.0, 0.0, 0.0]

            elif "python" in text:
                vector = [0.0, 1.0, 0.0]

            elif "docker" in text:
                vector = [0.0, 0.0, 1.0]

            else:
                vector = [1.0, 1.0, 1.0]

            vectors.append(vector)

        embeddings = np.asarray(
            vectors,
            dtype=np.float32
        )

        if kwargs.get("normalize_embeddings"):

            embeddings = embeddings / np.linalg.norm(
                embeddings,
                axis=1,
                keepdims=True
            )

        return embeddings

    model.encode.side_effect = fake_encode

    monkeypatch.setattr(
        rag_pipeline,
        "SentenceTransformer",
        lambda *args, **kwargs: model
    )

    return model


@pytest.fixture
def sample_documents():

    return [
        {
            "candidate_id": "CAND_001",
            "filename": "CAND_001.txt",
            "filepath": "data/resumes/CAND_001.txt",
            "content": (
                "Candidate ID: CAND_001\n"
                "Frontend Developer\n"
                "React JavaScript"
            )
        },
        {
            "candidate_id": "CAND_002",
            "filename": "CAND_002.txt",
            "filepath": "data/resumes/CAND_002.txt",
            "content": (
                "Candidate ID: CAND_002\n"
                "Backend Developer\n"
                "Python Django"
            )
        },
        {
            "candidate_id": "CAND_003",
            "filename": "CAND_003.txt",
            "filepath": "data/resumes/CAND_003.txt",
            "content": (
                "Candidate ID: CAND_003\n"
                "DevOps Engineer\n"
                "Docker Kubernetes"
            )
        }
    ]


@pytest.fixture
def pipeline(
    mock_embedding_model,
    sample_documents,
    monkeypatch
):

    instance = RAGPipeline()

    files = [
        {
            "name": document["filename"],
            "filepath": document["filepath"]
        }
        for document in sample_documents
    ]

    contents = {
        document["filepath"]: document["content"]
        for document in sample_documents
    }

    monkeypatch.setattr(
        rag_pipeline,
        "list_files",
        lambda directory: files
    )

    monkeypatch.setattr(
        rag_pipeline,
        "read_file",
        lambda filepath: {
            "success": True,
            "content": contents[filepath]
        }
    )

    return instance


@pytest.fixture
def indexed_pipeline(pipeline):

    pipeline.build_index()

    return pipeline


# --------------------------------------------------
# 2. TOKENIZATION TESTS
# --------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("React JavaScript", ["react", "javascript"]),
        ("PYTHON Django", ["python", "django"]),
        ("REST API", ["rest", "api"]),
        ("Node.js", ["node.js"]),
        ("CI/CD", ["ci/cd"]),
        ("Scikit-learn", ["scikit-learn"]),
        ("React, Python!", ["react", "python"]),
        ("", []),
        ("!!!", [])
    ]
)
def test_tokenize(text, expected):

    assert RAGPipeline.tokenize(text) == expected


# --------------------------------------------------
# 3. RESUME LOADING TESTS
# --------------------------------------------------

def test_load_valid_resumes(pipeline):

    documents = pipeline.load_resumes()

    assert len(documents) == 3
    assert len(pipeline.documents) == 3

    assert documents[0]["candidate_id"] == "CAND_001"


def test_loaded_document_structure(pipeline):

    documents = pipeline.load_resumes()

    required_fields = {
        "candidate_id",
        "filename",
        "filepath",
        "content"
    }

    for document in documents:

        assert required_fields.issubset(
            document.keys()
        )

        assert document["content"]


def test_load_empty_resume_directory(
    pipeline,
    monkeypatch
):

    monkeypatch.setattr(
        rag_pipeline,
        "list_files",
        lambda directory: []
    )

    assert pipeline.load_resumes() == []


def test_load_directory_failure(
    pipeline,
    monkeypatch
):

    monkeypatch.setattr(
        rag_pipeline,
        "list_files",
        lambda directory: [
            {
                "success": False,
                "error": "Directory not found"
            }
        ]
    )

    with pytest.raises(
        RuntimeError,
        match="Directory not found"
    ):

        pipeline.load_resumes()


def test_load_resume_read_failure(
    pipeline,
    monkeypatch
):

    monkeypatch.setattr(
        rag_pipeline,
        "read_file",
        lambda filepath: {
            "success": False,
            "error": "Unable to read file"
        }
    )

    with pytest.raises(
        RuntimeError,
        match="Unable to read"
    ):

        pipeline.load_resumes()


def test_load_empty_resume(
    pipeline,
    monkeypatch
):

    monkeypatch.setattr(
        rag_pipeline,
        "read_file",
        lambda filepath: {
            "success": True,
            "content": "   "
        }
    )

    with pytest.raises(
        ValueError,
        match="Empty resume"
    ):

        pipeline.load_resumes()


def test_load_missing_candidate_id(
    pipeline,
    monkeypatch
):

    monkeypatch.setattr(
        rag_pipeline,
        "read_file",
        lambda filepath: {
            "success": True,
            "content": "Python Developer"
        }
    )

    with pytest.raises(
        ValueError,
        match="Missing candidate ID"
    ):

        pipeline.load_resumes()


def test_load_duplicate_candidate_ids(
    pipeline,
    monkeypatch
):

    monkeypatch.setattr(
        rag_pipeline,
        "read_file",
        lambda filepath: {
            "success": True,
            "content": (
                "Candidate ID: CAND_001\n"
                "React Developer"
            )
        }
    )

    with pytest.raises(
        ValueError,
        match="Duplicate candidate IDs"
    ):

        pipeline.load_resumes()


# --------------------------------------------------
# 4. INDEX CREATION TESTS
# --------------------------------------------------

def test_initial_pipeline_state(pipeline):

    assert pipeline.documents == []
    assert pipeline.index is None
    assert pipeline.bm25 is None


def test_build_faiss_index(indexed_pipeline):

    assert indexed_pipeline.index is not None
    assert indexed_pipeline.index.ntotal == 3
    assert indexed_pipeline.index.d == 3


def test_build_bm25_index(indexed_pipeline):

    assert indexed_pipeline.bm25 is not None

    assert indexed_pipeline.bm25.corpus_size == 3


def test_build_index_requests_normalization(
    indexed_pipeline,
    mock_embedding_model
):

    kwargs = (
        mock_embedding_model.encode.call_args.kwargs
    )

    assert kwargs["normalize_embeddings"] is True


def test_build_index_empty_dataset(
    pipeline,
    monkeypatch
):

    monkeypatch.setattr(
        rag_pipeline,
        "list_files",
        lambda directory: []
    )

    with pytest.raises(
        ValueError,
        match="No resumes available"
    ):

        pipeline.build_index()


def test_ensure_index_builds_indexes(pipeline):

    pipeline._ensure_index()

    assert pipeline.index is not None
    assert pipeline.bm25 is not None


def test_ensure_index_reuses_existing_index(
    indexed_pipeline,
    monkeypatch
):

    mock_build = MagicMock()

    monkeypatch.setattr(
        indexed_pipeline,
        "build_index",
        mock_build
    )

    indexed_pipeline._ensure_index()

    mock_build.assert_not_called()


# --------------------------------------------------
# 5. SEMANTIC SEARCH TESTS
# --------------------------------------------------

def test_semantic_search_react(indexed_pipeline):

    results = indexed_pipeline.semantic_search(
        "React",
        top_k=1
    )

    assert len(results) == 1

    assert results[0]["candidate_id"] == "CAND_001"

    assert results[0]["semantic_score"] == pytest.approx(
        1.0
    )


def test_semantic_search_python(indexed_pipeline):

    results = indexed_pipeline.semantic_search(
        "Python",
        top_k=1
    )

    assert results[0]["candidate_id"] == "CAND_002"


def test_semantic_search_docker(indexed_pipeline):

    results = indexed_pipeline.semantic_search(
        "Docker",
        top_k=1
    )

    assert results[0]["candidate_id"] == "CAND_003"


def test_semantic_search_top_k(indexed_pipeline):

    results = indexed_pipeline.semantic_search(
        "React",
        top_k=2
    )

    assert len(results) == 2


def test_semantic_search_excessive_top_k(
    indexed_pipeline
):

    results = indexed_pipeline.semantic_search(
        "React",
        top_k=100
    )

    assert len(results) == 3


def test_semantic_search_score_order(
    indexed_pipeline
):

    results = indexed_pipeline.semantic_search(
        "React",
        top_k=3
    )

    scores = [
        item["semantic_score"]
        for item in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


# --------------------------------------------------
# 6. KEYWORD SEARCH TESTS
# --------------------------------------------------

def test_keyword_search_react(indexed_pipeline):

    results = indexed_pipeline.keyword_search(
        "React",
        top_k=3
    )

    assert len(results) == 1
    assert results[0]["candidate_id"] == "CAND_001"
    assert results[0]["keyword_score"] > 0


def test_keyword_search_case_insensitive(
    indexed_pipeline
):

    results = indexed_pipeline.keyword_search(
        "PYTHON",
        top_k=3
    )

    assert results[0]["candidate_id"] == "CAND_002"


def test_keyword_search_multiple_terms(
    indexed_pipeline
):

    results = indexed_pipeline.keyword_search(
        "Docker Kubernetes",
        top_k=3
    )

    assert results[0]["candidate_id"] == "CAND_003"


def test_keyword_search_no_match(indexed_pipeline):

    results = indexed_pipeline.keyword_search(
        "UnrelatedTechnology",
        top_k=3
    )

    assert results == []


def test_keyword_search_no_valid_tokens(
    indexed_pipeline
):

    assert indexed_pipeline.keyword_search(
        "!!!"
    ) == []


def test_keyword_search_top_k(indexed_pipeline):

    results = indexed_pipeline.keyword_search(
        "React Python Docker",
        top_k=1
    )

    assert len(results) == 1


# --------------------------------------------------
# 7. COMMON SEARCH INPUT VALIDATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "method",
    [
        "semantic_search",
        "keyword_search",
        "hybrid_search"
    ]
)
@pytest.mark.parametrize(
    "query, top_k",
    [
        ("", 10),
        ("   ", 10),
        ("React", 0),
        ("React", -1)
    ]
)
def test_invalid_search_inputs(
    pipeline,
    method,
    query,
    top_k
):

    search = getattr(pipeline, method)

    assert search(query, top_k=top_k) == []

    # Invalid inputs should not initialize indexes.
    assert pipeline.index is None


# --------------------------------------------------
# 8. HYBRID SEARCH AND RRF TESTS
# --------------------------------------------------

def test_hybrid_search_relevant_candidate(
    indexed_pipeline
):

    results = indexed_pipeline.hybrid_search(
        "React",
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["candidate_id"] == "CAND_001"


def test_hybrid_search_response_fields(
    indexed_pipeline
):

    results = indexed_pipeline.hybrid_search(
        "React",
        top_k=3
    )

    required_fields = {
        "candidate_id",
        "filename",
        "filepath",
        "content",
        "semantic_score",
        "keyword_score",
        "rrf_score"
    }

    for item in results:

        assert required_fields.issubset(
            item.keys()
        )


def test_hybrid_search_rrf_calculation(
    indexed_pipeline
):

    results = indexed_pipeline.hybrid_search(
        "React",
        top_k=1
    )

    # Candidate ranks first in both search methods.
    expected_score = (
        1 / (60 + 1)
        + 1 / (60 + 1)
    )

    assert results[0]["rrf_score"] == pytest.approx(
        expected_score
    )


def test_hybrid_search_no_duplicate_candidates(
    indexed_pipeline
):

    results = indexed_pipeline.hybrid_search(
        "React Python Docker",
        top_k=3
    )

    ids = [
        item["candidate_id"]
        for item in results
    ]

    assert len(ids) == len(set(ids))


def test_hybrid_search_top_k(indexed_pipeline):

    results = indexed_pipeline.hybrid_search(
        "React",
        top_k=2
    )

    assert len(results) == 2


def test_hybrid_search_excessive_top_k(
    indexed_pipeline
):

    results = indexed_pipeline.hybrid_search(
        "React",
        top_k=100
    )

    assert len(results) == 3


def test_hybrid_search_rrf_order(indexed_pipeline):

    results = indexed_pipeline.hybrid_search(
        "React",
        top_k=3
    )

    scores = [
        item["rrf_score"]
        for item in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_hybrid_search_without_keyword_match(
    indexed_pipeline
):

    results = indexed_pipeline.hybrid_search(
        "UnrelatedTechnology",
        top_k=3
    )

    assert len(results) == 3

    for item in results:

        assert item["keyword_score"] == 0.0
        assert item["rrf_score"] > 0


def test_hybrid_search_rrf_tiebreaker(
    indexed_pipeline,
    sample_documents,
    monkeypatch
):

    first = sample_documents[0]
    second = sample_documents[1]

    monkeypatch.setattr(
        indexed_pipeline,
        "semantic_search",
        lambda *args, **kwargs: [
            {**first, "semantic_score": 1.0},
            {**second, "semantic_score": 0.8}
        ]
    )

    monkeypatch.setattr(
        indexed_pipeline,
        "keyword_search",
        lambda *args, **kwargs: [
            {**second, "keyword_score": 2.0},
            {**first, "keyword_score": 1.0}
        ]
    )

    results = indexed_pipeline.hybrid_search(
        "React Python",
        top_k=2
    )

    assert results[0]["rrf_score"] == pytest.approx(
        results[1]["rrf_score"]
    )

    assert results[0]["candidate_id"] == "CAND_001"


# --------------------------------------------------
# 9. RAG TOOL WRAPPER TESTS
# --------------------------------------------------

@pytest.fixture
def mock_rag_tool_pipeline(monkeypatch):

    instance = MagicMock()

    instance.hybrid_search.return_value = [
        {
            "candidate_id": "CAND_001",
            "filename": "CAND_001.txt",
            "content": "React Developer",
            "semantic_score": 0.987654321,
            "keyword_score": 2.123456789,
            "rrf_score": 0.032786885
        }
    ]

    monkeypatch.setattr(
        rag_tools,
        "get_rag_pipeline",
        lambda: instance
    )

    return instance


def test_search_resumes_success(
    mock_rag_tool_pipeline
):

    result = rag_tools.search_resumes.invoke({
        "query": "React",
        "top_k": 1
    })

    assert result["success"] is True
    assert result["query"] == "React"
    assert result["total_candidates"] == 1

    assert result["candidates"][0][
        "candidate_id"
    ] == "CAND_001"

    mock_rag_tool_pipeline.hybrid_search.assert_called_once_with(
        query="React",
        top_k=1
    )


def test_search_resumes_retrieval_rank(
    mock_rag_tool_pipeline
):

    result = rag_tools.search_resumes.invoke({
        "query": "React",
        "top_k": 1
    })

    assert result["candidates"][0][
        "retrieval_rank"
    ] == 1


def test_search_resumes_score_rounding(
    mock_rag_tool_pipeline
):

    result = rag_tools.search_resumes.invoke({
        "query": "React",
        "top_k": 1
    })

    candidate = result["candidates"][0]

    assert candidate["semantic_score"] == 0.987654
    assert candidate["keyword_score"] == 2.123457
    assert candidate["rrf_score"] == 0.032787


@pytest.mark.parametrize(
    "query",
    ["", "   "]
)
def test_search_resumes_empty_query(query):

    result = rag_tools.search_resumes.invoke({
        "query": query,
        "top_k": 10
    })

    assert result["success"] is False
    assert result["candidates"] == []
    assert "Search query cannot be empty" in result["error"]


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 101]
)
def test_search_resumes_invalid_top_k(top_k):

    result = rag_tools.search_resumes.invoke({
        "query": "React",
        "top_k": top_k
    })

    assert result["success"] is False
    assert result["candidates"] == []
    assert "between 1 and 100" in result["error"]


def test_search_resumes_no_results(
    mock_rag_tool_pipeline
):

    mock_rag_tool_pipeline.hybrid_search.return_value = []

    result = rag_tools.search_resumes.invoke({
        "query": "React",
        "top_k": 10
    })

    assert result["success"] is True
    assert result["total_candidates"] == 0
    assert result["candidates"] == []


def test_search_resumes_pipeline_failure(
    mock_rag_tool_pipeline
):

    mock_rag_tool_pipeline.hybrid_search.side_effect = (
        RuntimeError("Retrieval pipeline failed")
    )

    result = rag_tools.search_resumes.invoke({
        "query": "React",
        "top_k": 10
    })

    assert result["success"] is False
    assert result["candidates"] == []
    assert "Retrieval pipeline failed" in result["error"]


# --------------------------------------------------
# 10. PIPELINE CACHE TESTS
# --------------------------------------------------

@pytest.fixture
def cached_pipeline_factory(monkeypatch):

    rag_tools.refresh_rag_pipeline()

    factory = MagicMock(
        side_effect=lambda: MagicMock()
    )

    monkeypatch.setattr(
        rag_tools,
        "RAGPipeline",
        factory
    )

    yield factory

    rag_tools.refresh_rag_pipeline()


def test_pipeline_cache_reuse(
    cached_pipeline_factory
):

    first = rag_tools.get_rag_pipeline()
    second = rag_tools.get_rag_pipeline()

    assert first is second

    cached_pipeline_factory.assert_called_once()

    first.build_index.assert_called_once()


def test_refresh_rag_pipeline(
    cached_pipeline_factory
):

    first = rag_tools.get_rag_pipeline()

    rag_tools.refresh_rag_pipeline()

    second = rag_tools.get_rag_pipeline()

    assert first is not second

    assert cached_pipeline_factory.call_count == 2

    first.build_index.assert_called_once()
    second.build_index.assert_called_once()
