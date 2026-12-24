
"""Validate the synthetic resume dataset."""

import json
from collections import Counter

from config import Config
from tools.file_tools import read_file, list_files


def test_total_resumes():
    """Verify that exactly 100 resumes exist."""

    files = list_files(str(Config.RESUME_DIR))

    assert len(files) == 100


def test_resume_formats():
    """Verify the expected file format distribution."""

    files = list_files(str(Config.RESUME_DIR))

    counts = Counter(
        file["extension"] for file in files
    )

    assert counts[".txt"] == 40
    assert counts[".pdf"] == 30
    assert counts[".docx"] == 30


def test_all_resumes_readable():
    """Verify text extraction from every resume."""

    files = list_files(str(Config.RESUME_DIR))

    for file in files:

        result = read_file(file["filepath"])

        assert result["success"], file["name"]
        assert result["content"].strip(), file["name"]

        assert "Candidate ID:" in result["content"]
        assert "Technical Skills" in result["content"]
        assert "SYNTHETIC RESUME" in result["content"]


def test_candidate_metadata():
    """Verify candidate metadata completeness."""

    path = Config.RESUME_DIR.parent / "candidate_metadata.json"

    candidates = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert len(candidates) == 100

    candidate_ids = {
        candidate["candidate_id"]
        for candidate in candidates
    }

    assert len(candidate_ids) == 100

    for candidate in candidates:

        assert candidate["synthetic"] is True
        assert candidate["skills"]
        assert 0 <= candidate["experience_years"] <= 12

        resume_path = (
            Config.RESUME_DIR / candidate["filename"]
        )

        assert resume_path.is_file()

        result = read_file(str(resume_path))

        assert result["success"]
        assert candidate["candidate_id"] in result["content"]


def test_role_distribution():
    """Verify the distribution of technical profiles."""

    path = Config.RESUME_DIR.parent / "candidate_metadata.json"

    candidates = json.loads(
        path.read_text(encoding="utf-8")
    )

    counts = Counter(
        candidate["role"] for candidate in candidates
    )

    assert counts == {
        "Frontend Developer": 20,
        "Backend Developer": 20,
        "Full Stack Developer": 15,
        "AI/ML Engineer": 15,
        "Data Scientist": 10,
        "Data Engineer": 10,
        "DevOps Engineer": 10
    }
